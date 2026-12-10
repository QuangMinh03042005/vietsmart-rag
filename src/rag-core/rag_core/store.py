"""SQLite lưu tài liệu, chunk và vector — không ORM, không thư viện ngoài.

Thiết kế bảng và lý do: docs/rag-core/store.md
"""

import json
import sqlite3
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from rag_core.chunker import Chunk

SCHEMA_VERSION = 1
PIPELINE_VERSION = "core-v1"

_MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE documents (
          id               TEXT PRIMARY KEY,
          sha256           TEXT NOT NULL UNIQUE,
          filename         TEXT NOT NULL,
          title            TEXT NOT NULL,
          page_count       INTEGER NOT NULL,
          char_count       INTEGER NOT NULL,
          chunk_count      INTEGER NOT NULL,
          pipeline_version TEXT NOT NULL,
          embedding_model  TEXT NOT NULL,
          embedding_dim    INTEGER NOT NULL,
          status           TEXT NOT NULL DEFAULT 'ready',
          error            TEXT,
          metadata_json    TEXT NOT NULL DEFAULT '{}',
          created_at       TEXT NOT NULL,
          updated_at       TEXT NOT NULL
        );

        CREATE TABLE chunks (
          id           TEXT PRIMARY KEY,
          document_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
          ordinal      INTEGER NOT NULL,
          text         TEXT NOT NULL,
          section_path TEXT NOT NULL,
          page_from    INTEGER NOT NULL,
          page_to      INTEGER NOT NULL,
          char_count   INTEGER NOT NULL,
          UNIQUE (document_id, ordinal)
        );

        CREATE TABLE chunk_vectors (
          chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
          model    TEXT NOT NULL,
          dim      INTEGER NOT NULL,
          vector   BLOB NOT NULL
        );

        CREATE INDEX idx_chunks_document ON chunks(document_id);
        """,
    )
]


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


@dataclass(frozen=True, slots=True)
class NewDocument:
    sha256: str
    filename: str
    title: str
    page_count: int
    char_count: int
    pipeline_version: str = PIPELINE_VERSION
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class StoreStats:
    documents: int
    chunks: int
    embedding_model: str
    embedding_dim: int
    db_bytes: int


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _row_to_document(row: sqlite3.Row) -> DocumentRow:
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
    )


class Store:
    """Một kết nối SQLite dùng chung; ghi tuần tự trong transaction."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        # API chạy handler trong threadpool -> mỗi thread một connection riêng.
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self.init_schema()

    @property
    def _conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            self._local.conn = conn
            with self._conns_lock:
                self._conns.append(conn)
        return conn

    def close(self) -> None:
        with self._conns_lock:
            conns, self._conns = self._conns, []
        for conn in conns:
            conn.close()
        self._local = threading.local()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def init_schema(self) -> None:
        """Áp dụng migration còn thiếu theo PRAGMA user_version."""
        version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        for target, script in _MIGRATIONS:
            if target <= version:
                continue
            self._conn.executescript(script)
            self._conn.execute(f"PRAGMA user_version = {target}")
            self._conn.commit()

    def add_document(
        self,
        document: NewDocument,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        *,
        embedding_model: str,
        force: bool = False,
    ) -> str:
        """Ghi tài liệu + chunk + vector trong 1 transaction; trả document id."""
        if len(chunks) != len(vectors):
            raise ValueError(f"Số chunk ({len(chunks)}) khác số vector ({len(vectors)})")
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"Vector phải là ma trận 2 chiều, nhận được {matrix.shape}")
        existing = self.find_by_sha(document.sha256)
        if existing is not None:
            if not force:
                return existing.id
            self.delete_document(existing.id)

        now = _utc_now()
        document_id = str(uuid.uuid4())
        metadata_json = json.dumps(document.metadata or {}, ensure_ascii=False, sort_keys=True)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO documents (
                    id, sha256, filename, title, page_count, char_count, chunk_count,
                    pipeline_version, embedding_model, embedding_dim, status, error,
                    metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ready', NULL, ?, ?, ?)
                """,
                (
                    document_id,
                    document.sha256,
                    document.filename,
                    document.title,
                    document.page_count,
                    document.char_count,
                    len(chunks),
                    document.pipeline_version,
                    embedding_model,
                    int(matrix.shape[1]) if matrix.size else 0,
                    metadata_json,
                    now,
                    now,
                ),
            )
            for chunk, vector in zip(chunks, matrix, strict=True):
                chunk_id = str(uuid.uuid4())
                self._conn.execute(
                    """
                    INSERT INTO chunks (
                        id, document_id, ordinal, text, section_path,
                        page_from, page_to, char_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        document_id,
                        chunk.ordinal,
                        chunk.text,
                        chunk.section_path,
                        chunk.page_from,
                        chunk.page_to,
                        len(chunk.text),
                    ),
                )
                self._conn.execute(
                    "INSERT INTO chunk_vectors (chunk_id, model, dim, vector) VALUES (?, ?, ?, ?)",
                    (
                        chunk_id,
                        embedding_model,
                        int(vector.shape[0]),
                        vector.astype(np.float32, copy=False).tobytes(),
                    ),
                )
        return document_id

    def find_by_sha(self, sha256: str) -> DocumentRow | None:
        row = self._conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return None if row is None else _row_to_document(row)

    def get_document(self, document_id: str) -> DocumentRow | None:
        row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return None if row is None else _row_to_document(row)

    def list_documents(self) -> list[DocumentRow]:
        rows = self._conn.execute(
            "SELECT * FROM documents ORDER BY created_at DESC, title"
        ).fetchall()
        return [_row_to_document(row) for row in rows]

    def delete_document(self, document_id: str) -> bool:
        with self._conn:
            cursor = self._conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return cursor.rowcount > 0

    def load_corpus(self) -> tuple[list[Chunk], np.ndarray]:
        """Nạp toàn bộ chunk + vector theo thứ tự ổn định để dựng chỉ mục."""
        rows = self._conn.execute(
            """
            SELECT c.*, d.title, v.vector, v.dim
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            JOIN chunk_vectors v ON v.chunk_id = c.id
            ORDER BY d.created_at, c.document_id, c.ordinal
            """
        ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        dims = {row["dim"] for row in rows}
        if len(dims) != 1:
            raise ValueError(f"Corpus trộn nhiều số chiều vector: {sorted(dims)}")
        chunks = [
            Chunk(
                ordinal=row["ordinal"],
                text=row["text"],
                page_from=row["page_from"],
                page_to=row["page_to"],
                section_path=row["section_path"],
                document=row["title"],
                document_id=row["document_id"],
            )
            for row in rows
        ]
        vectors = np.stack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows]).astype(
            np.float32, copy=False
        )
        return chunks, vectors

    def list_chunks(self, document_id: str, *, limit: int = 100, offset: int = 0) -> list[Chunk]:
        """Chunk của một tài liệu, không kèm vector."""
        rows = self._conn.execute(
            """
            SELECT c.*, d.title FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.document_id = ?
            ORDER BY c.ordinal LIMIT ? OFFSET ?
            """,
            (document_id, limit, offset),
        ).fetchall()
        return [
            Chunk(
                ordinal=row["ordinal"],
                text=row["text"],
                page_from=row["page_from"],
                page_to=row["page_to"],
                section_path=row["section_path"],
                document=row["title"],
                document_id=row["document_id"],
            )
            for row in rows
        ]

    def stats(self) -> StoreStats:
        documents = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        chunks = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        latest = self._conn.execute(
            "SELECT embedding_model, embedding_dim FROM documents ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        size = sum(member.stat().st_size for member in self.path.parent.glob(f"{self.path.name}*"))
        return StoreStats(
            documents=documents,
            chunks=chunks,
            embedding_model="" if latest is None else latest["embedding_model"],
            embedding_dim=0 if latest is None else latest["embedding_dim"],
            db_bytes=size,
        )

    def count_orphans(self) -> int:
        """Đếm chunk mồ côi; cascade đúng thì luôn bằng 0."""
        return int(
            self._conn.execute(
                "SELECT COUNT(*) FROM chunks c LEFT JOIN documents d ON d.id = c.document_id "
                "WHERE d.id IS NULL"
            ).fetchone()[0]
        )

    def check_compat(
        self,
        embedding_model: str,
        pipeline_version: str = PIPELINE_VERSION,
    ) -> list[str]:
        """Trả danh sách tài liệu cần re-ingest khi đổi model hoặc pipeline."""
        rows = self._conn.execute(
            """
            SELECT title, embedding_model, pipeline_version FROM documents
            WHERE embedding_model != ? OR pipeline_version != ?
            ORDER BY title
            """,
            (embedding_model, pipeline_version),
        ).fetchall()
        return [
            f"{row['title']}: model {row['embedding_model']}, pipeline {row['pipeline_version']}"
            for row in rows
        ]
