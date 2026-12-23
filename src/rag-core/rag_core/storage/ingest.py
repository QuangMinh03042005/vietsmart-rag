"""Một lần ingest file: parse → chunk → embed → ghi SQLite.

Dùng chung cho CLI (--ingest) và API (POST /v1/documents).
Chi tiết: docs/rag-core/store.md và docs/rag-core/api.md
"""

import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rag_core.chunking.chunker import build_embed_text, chunk_document
from rag_core.config import Settings
from rag_core.readers.registry import read_document_pages
from rag_core.storage.models import NewDocument, PageMeta
from rag_core.storage.store import Store

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from rag_core.search.embedder import EmbedderLike
    from rag_core.search.tagger import TaggerLike


@dataclass(frozen=True, slots=True)
class IngestResult:
    document_id: str
    title: str
    chunk_count: int
    deduped: bool


def ingest_file(
    store: Store,
    settings: Settings,
    path: Path,
    *,
    title: str | None = None,
    force: bool = False,
    embedder: "EmbedderLike | None" = None,
    tagger: "TaggerLike | None" = None,
    ocr: bool | None = None,
    force_ocr: bool = False,
) -> IngestResult:
    """Ingest một file PDF; trùng sha256 thì trả bản cũ (trừ force)."""
    from rag_core.search.embedcache import load_or_embed
    from rag_core.search.tagger import get_tagger, tag_chunks_safe

    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    existing = store.find_by_sha(sha256)
    if existing is not None and not force:
        logger.info("ingest skip sha=%s title=%s", sha256[:8], existing.title)
        return IngestResult(existing.id, existing.title, existing.chunk_count, True)
    started = time.perf_counter()

    use_ocr = settings.ocr_engine.strip().lower() not in {"", "none", "off"} if ocr is None else ocr
    pages = read_document_pages(path, ocr=use_ocr, force_ocr=force_ocr)
    doc_title = title or path.stem
    chunks = chunk_document(
        pages,
        title=doc_title,
        max_chars=settings.max_chunk_chars,
        overlap_chars=settings.chunk_overlap_chars,
        min_chars=settings.min_chunk_chars,
    )
    active_tagger = tagger if tagger is not None else get_tagger(settings)
    chunks = tag_chunks_safe(chunks, doc_title, active_tagger)
    if embedder is None:
        from rag_core.search.embedder import get_embedder

        embedder = get_embedder()
    texts = [build_embed_text(chunk, doc_title) for chunk in chunks]
    vectors = load_or_embed(texts, settings.embedding_cache, embedder)
    scan_pages = sum(1 for page in pages if page.source == "ocr")
    suffix = path.suffix.lower().lstrip(".")
    kind_by_suffix = {
        "docx": "docx",
        "xlsx": "xlsx",
        "pptx": "pptx",
        "html": "html",
        "htm": "html",
        "md": "md",
        "csv": "csv",
        "txt": "txt",
        "eml": "eml",
    }
    kind = kind_by_suffix.get(
        suffix, "pdf_scan" if scan_pages == len(pages) else "mixed" if scan_pages else "pdf_text"
    )
    ocr_engine = next((page.ocr_engine for page in pages if page.ocr_engine), None)
    page_metas = tuple(
        PageMeta(
            page_no=page.page_no,
            source=page.source,
            chars=len(page.markdown),
            confidence=page.confidence if page.source == "ocr" else None,
        )
        for page in pages
    )
    document_id = store.add_document(
        NewDocument(
            sha256=sha256,
            filename=path.name,
            title=doc_title,
            page_count=len(pages),
            char_count=sum(len(page.markdown) for page in pages),
            metadata={"source": str(path)},
            kind=kind,
            ocr_engine=ocr_engine,
            scan_pages=scan_pages,
            pages=page_metas,
        ),
        chunks,
        vectors,
        embedding_model=settings.embed_model,
        force=force,
        min_confidence=settings.ocr_min_confidence,
    )
    logger.info(
        "ingest file=%s sha=%s pages_text=%d pages_ocr=%d chunks=%d kind=%s %.1fs",
        path.name,
        sha256[:8],
        len(pages) - scan_pages,
        scan_pages,
        len(chunks),
        kind,
        time.perf_counter() - started,
    )
    return IngestResult(document_id, doc_title, len(chunks), False)
