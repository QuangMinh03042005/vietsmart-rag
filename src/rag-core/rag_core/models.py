"""Kiểu dữ liệu của tầng store."""

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from rag_core.schema import PIPELINE_VERSION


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
