"""Kiểu dữ liệu của tầng store."""

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rag_core.chunking.chunker import Chunk
from rag_core.storage.schema import PIPELINE_VERSION


@dataclass(frozen=True, slots=True)
class DocumentRow:
    id: str
    sha256: str
    filename: str
    title: str
    page_count: int
    char_count: int
    chunk_count: int
    pipeline_version: str
    embedding_model: str
    embedding_dim: int
    status: str
    error: str | None
    metadata_json: str
    created_at: str
    updated_at: str
    kind: str = "pdf_text"
    ocr_engine: str | None = None
    scan_pages: int = 0


@dataclass(frozen=True, slots=True)
class PageMeta:
    page_no: int
    source: str
    chars: int
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class NewDocument:
    sha256: str
    filename: str
    title: str
    page_count: int
    char_count: int
    pipeline_version: str = PIPELINE_VERSION
    metadata: Mapping[str, Any] | None = None
    kind: str = "pdf_text"
    ocr_engine: str | None = None
    scan_pages: int = 0
    pages: tuple[PageMeta, ...] = ()


@dataclass(frozen=True, slots=True)
class PageRow:
    page_no: int
    source: str
    chars: int
    confidence: float | None


@dataclass(frozen=True, slots=True)
class TagTargetRow:
    id: str
    title: str
    section_path: str
    text: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StoreStats:
    documents: int
    chunks: int
    embedding_model: str
    embedding_dim: int
    db_bytes: int


def row_to_document(row: sqlite3.Row) -> DocumentRow:
    """Chuyển row sqlite3 thành DocumentRow (dùng nội bộ store)."""
    return DocumentRow(
        id=row["id"],
        sha256=row["sha256"],
        filename=row["filename"],
        title=row["title"],
        page_count=row["page_count"],
        char_count=row["char_count"],
        chunk_count=row["chunk_count"],
        pipeline_version=row["pipeline_version"],
        embedding_model=row["embedding_model"],
        embedding_dim=row["embedding_dim"],
        status=row["status"],
        error=row["error"],
        metadata_json=row["metadata_json"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        kind=row["kind"],
        ocr_engine=row["ocr_engine"],
        scan_pages=row["scan_pages"],
    )


def parse_tags_json(raw: object) -> tuple[str, ...]:
    """Đọc cột tags_json thành tuple[str, ...]; dữ liệu hỏng/rỗng trả tuple rỗng."""
    if not isinstance(raw, str) or not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except ValueError:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed)


def row_to_chunk(row: sqlite3.Row) -> Chunk:
    """Chuyển row sqlite3 (JOIN documents.title) thành Chunk."""
    return Chunk(
        ordinal=row["ordinal"],
        text=row["text"],
        page_from=row["page_from"],
        page_to=row["page_to"],
        section_path=row["section_path"],
        document=row["title"],
        document_id=row["document_id"],
        verified=bool(row["verified"]),
        confidence=float(row["confidence"]),
        tags=parse_tags_json(row["tags_json"]),
    )


def row_to_page(row: sqlite3.Row) -> PageRow:
    """Chuyển row sqlite3 của bảng pages thành PageRow."""
    return PageRow(
        page_no=row["page_no"],
        source=row["source"],
        chars=row["chars"],
        confidence=row["confidence"],
    )


def chunk_confidence(chunk: Chunk, pages: Sequence[PageMeta]) -> float:
    """Tính độ tin cậy thấp nhất trong các trang mà chunk phủ (trang text = 1.0)."""
    page_scores = {
        page.page_no: (
            page.confidence if page.source == "ocr" and page.confidence is not None else 1.0
        )
        for page in pages
    }
    scores = [page_scores.get(no, 1.0) for no in range(chunk.page_from, chunk.page_to + 1)]
    return min(scores, default=1.0)
