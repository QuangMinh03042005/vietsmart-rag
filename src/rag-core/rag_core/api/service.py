"""Tầng service của API: corpus trong RAM, snapshot nguyên tử.

Chi tiết: docs/rag-core/api.md
"""

import logging
import shutil
import threading
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rag_core.chunking.chunker import Chunk
from rag_core.config import Settings
from rag_core.search.index import ChunkIndex, SearchHit
from rag_core.search.reranker import get_reranker, search_with_rerank
from rag_core.storage.ingest import IngestResult, ingest_file
from rag_core.storage.models import StoreStats
from rag_core.storage.store import Store

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Corpus:
    """Bộ dữ liệu bất biến: chunks, vectors và index luôn khớp nhau."""

    chunks: tuple[Chunk, ...] = ()
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    index: ChunkIndex | None = None


@dataclass(frozen=True, slots=True)
class Job:
    id: str
    status: str  # processing | done | failed
    document_id: str | None = None
    error: str | None = None


class Service:
    """Store + corpus; reload dựng Corpus mới rồi swap một lần dưới lock."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = Store(settings.db_path)
        self._lock = threading.Lock()
        self._corpus = Corpus()
        self._stats = self.store.stats()
        self._stale: list[str] = []
        self._jobs: dict[str, Job] = {}
        self._jobs_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        self.reload()

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        self.store.close()

    def snapshot(self) -> Corpus:
        """Trả corpus hiện tại; caller dùng nguyên bộ, không đọc lẻ chunks/vectors."""
        with self._lock:
            return self._corpus

    @property
    def stats(self) -> StoreStats:
        return self._stats

    @property
    def stale_documents(self) -> list[str]:
        return list(self._stale)

    def reload(self) -> None:
        chunks, vectors = self.store.load_corpus()
        index = ChunkIndex(chunks, vectors) if chunks else None
        stats = self.store.stats()
        stale = self.store.check_compat(self.settings.embed_model)
        with self._lock:
            self._corpus = Corpus(tuple(chunks), vectors, index)
            self._stats = stats
            self._stale = stale
        logger.info(
            "corpus docs=%d chunks=%d stale=%d",
            stats.documents,
            stats.chunks,
            len(stale),
        )
        if stale:
            logger.warning("%d tài liệu cần re-ingest: %s", len(stale), stale[0])

    def search(
        self,
        query: str,
        top_k: int,
        *,
        tags: Sequence[str] = (),
        tag_mode: str = "any",
        document_ids: Sequence[str] = (),
    ) -> list[SearchHit]:
        corpus = self.snapshot()
        if corpus.index is None:
            return []
        from rag_core.search.embedder import get_embedder

        started = time.perf_counter()
        hits = search_with_rerank(
            corpus.index,
            query,
            get_embedder().embed([query])[0],
            top_k=top_k,
            reranker=get_reranker(self.settings),
            tags=tags,
            tag_mode=tag_mode,
            document_ids=document_ids,
        )
        top = hits[0] if hits else None
        logger.info(
            "search q_len=%d top_k=%d hits=%d tags=%d docs=%d top=%s weak=%s rerank=%s %.1fms",
            len(query),
            top_k,
            len(hits),
            len(tags),
            len(document_ids),
            f"{top.score_dense:.3f}" if top else "-",
            top.weak_match if top else "-",
            f"{top.score_rerank:.3f}" if top and top.score_rerank is not None else "-",
            (time.perf_counter() - started) * 1000,
        )
        return hits

    def ingest(self, path: Path, *, title: str | None) -> IngestResult:
        result = ingest_file(self.store, self.settings, path, title=title)
        self.reload()
        return result

    def start_ingest(self, path: Path, *, title: str | None) -> Job:
        """Chạy ingest trong 1 worker; trả job để client poll."""
        job = Job(id=str(uuid.uuid4()), status="processing")
        with self._jobs_lock:
            self._jobs[job.id] = job
        logger.info("job start id=%s file=%s title=%s", job.id[:8], path.name, title)
        self._executor.submit(self._run_job, job.id, path, title)
        return job

    def _run_job(self, job_id: str, path: Path, title: str | None) -> None:
        started = time.perf_counter()
        try:
            result = self.ingest(path, title=title)
            job = Job(id=job_id, status="done", document_id=result.document_id)
            logger.info(
                "job done id=%s doc=%s chunks=%d %.1fs",
                job_id[:8],
                result.document_id[:8],
                result.chunk_count,
                time.perf_counter() - started,
            )
        except Exception as exc:  # giữ lỗi cho client, không làm chết worker
            logger.exception("job failed id=%s", job_id[:8])
            job = Job(id=job_id, status="failed", error=str(exc))
        with self._jobs_lock:
            self._jobs[job_id] = job

    def get_job(self, job_id: str) -> Job | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def delete(self, document_id: str) -> bool:
        """Xoá DB (cascade) và file PDF đã lưu; reload corpus."""
        row = self.store.get_document(document_id)
        if row is None:
            return False
        self.store.delete_document(document_id)
        suffix = Path(row.filename).suffix.lower() or ".pdf"
        (self.settings.pdf_dir / f"{row.sha256}{suffix}").unlink(missing_ok=True)
        shutil.rmtree(self.settings.pages_dir / row.sha256, ignore_errors=True)
        self.reload()
        return True
