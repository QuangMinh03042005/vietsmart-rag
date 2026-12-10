"""Tầng service của API: corpus trong RAM, snapshot nguyên tử.

Chi tiết: docs/rag-core/api.md
"""

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rag_core.chunker import Chunk
from rag_core.config import Settings
from rag_core.index import ChunkIndex, SearchHit
from rag_core.ingest import IngestResult, ingest_file
from rag_core.models import StoreStats
from rag_core.store import Store

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Corpus:
    """Bộ dữ liệu bất biến: chunks, vectors và index luôn khớp nhau."""

    chunks: tuple[Chunk, ...] = ()
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    index: ChunkIndex | None = None


class Service:
    """Store + corpus; reload dựng Corpus mới rồi swap một lần dưới lock."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = Store(settings.db_path)
        self._lock = threading.Lock()
        self._corpus = Corpus()
        self._stats = self.store.stats()
        self._stale: list[str] = []
        self.reload()

    def close(self) -> None:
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
        if stale:
            logger.warning("%d tài liệu cần re-ingest: %s", len(stale), stale[0])

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        corpus = self.snapshot()
        if corpus.index is None:
            return []
        from rag_core.embedder import get_embedder

        return corpus.index.search(query, get_embedder().embed([query])[0], top_k=top_k)

    def ingest(self, path: Path, *, title: str | None) -> IngestResult:
        result = ingest_file(self.store, self.settings, path, title=title)
        self.reload()
        return result

    def delete(self, document_id: str) -> bool:
        """Xoá DB (cascade) và file PDF đã lưu; reload corpus."""
        row = self.store.get_document(document_id)
        if row is None:
            return False
        self.store.delete_document(document_id)
        (self.settings.pdf_dir / f"{row.sha256}.pdf").unlink(missing_ok=True)
        self.reload()
        return True
