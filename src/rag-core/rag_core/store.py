"""SQLite lưu tài liệu, chunk và vector — không ORM, không thư viện ngoài.

DDL nằm ở schema.py, kiểu dữ liệu ở models.py. Chi tiết: docs/rag-core/store.md
"""

import json
import sqlite3
import threading
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from rag_core.chunker import Chunk
from rag_core.models import DocumentRow, NewDocument, PageRow, StoreStats, row_to_document
from rag_core.schema import MIGRATIONS, PIPELINE_VERSION


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    """Mỗi thread một connection SQLite; ghi trong transaction ngắn."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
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
        for target, script in MIGRATIONS:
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
        min_confidence: float = 0.75,
    ) -> str:
        """Ghi tài liệu + chunk + vector trong MỘT transaction; trả document id."""
        if len(chunks) != len(vectors):
            raise ValueError(f"Số chunk ({len(chunks)}) khác số vector ({len(vectors)})")
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"Vector phải là ma trận 2 chiều, nhận được {matrix.shape}")
        existing = self.find_by_sha(document.sha256)
        if existing is not None and not force:
            return existing.id

        now = _utc_now()
        document_id = str(uuid.uuid4())
        metadata_json = json.dumps(document.metadata or {}, ensure_ascii=False, sort_keys=True)
        # Xoá bản cũ và ghi bản mới trong cùng transaction: lỗi giữa chừng không mất dữ liệu.
        with self._conn:
            if existing is not None:
                self._conn.execute("DELETE FROM documents WHERE id = ?", (existing.id,))
            self._insert_document(
                document, document_id, len(chunks), embedding_model, matrix, metadata_json, now
            )
            page_confidence = {
                page.page_no: (
                    page.confidence if page.source == "ocr" and page.confidence is not None else 1.0
                )
                for page in document.pages
            }
            for chunk, vector in zip(chunks, matrix, strict=True):
                scores = [
                    page_confidence.get(page_no, 1.0)
                    for page_no in range(chunk.page_from, chunk.page_to + 1)
                ]
                score = min(scores, default=1.0)
                self._insert_chunk(
                    document_id,
                    chunk,
                    vector,
                    embedding_model,
                    verified=score >= min_confidence,
                    confidence=score,
                )
            self._insert_pages(document_id, document)
        return document_id

    def _insert_pages(self, document_id: str, document: NewDocument) -> None:
        for page in document.pages:
            self._conn.execute(
                """
                INSERT INTO pages (document_id, page_no, source, chars, confidence)
                VALUES (?, ?, ?, ?, ?)
                """,
                (document_id, page.page_no, page.source, page.chars, page.confidence),
            )

    def _insert_document(
        self,
        document: NewDocument,
        document_id: str,
        chunk_count: int,
        embedding_model: str,
        matrix: np.ndarray,
        metadata_json: str,
        now: str,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO documents (
                id, sha256, filename, title, page_count, char_count, chunk_count,
                pipeline_version, embedding_model, embedding_dim, status, error,
                metadata_json, created_at, updated_at, kind, ocr_engine, scan_pages
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ready', NULL, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                document.sha256,
                document.filename,
                document.title,
                document.page_count,
                document.char_count,
                chunk_count,
                document.pipeline_version,
                embedding_model,
                int(matrix.shape[1]) if matrix.size else 0,
                metadata_json,
                now,
                now,
                document.kind,
                document.ocr_engine,
                document.scan_pages,
            ),
        )

    def _insert_chunk(
        self,
        document_id: str,
        chunk: Chunk,
        vector: np.ndarray,
        embedding_model: str,
        *,
        verified: bool,
        confidence: float,
    ) -> None:
        chunk_id = str(uuid.uuid4())
        self._conn.execute(
            """
            INSERT INTO chunks (
                id, document_id, ordinal, text, section_path,
                page_from, page_to, char_count, verified, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                int(verified),
                confidence,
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

    def find_by_sha(self, sha256: str) -> DocumentRow | None:
        row = self._conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return None if row is None else row_to_document(row)

    def get_document(self, document_id: str) -> DocumentRow | None:
        row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return None if row is None else row_to_document(row)

    def list_documents(self) -> list[DocumentRow]:
        rows = self._conn.execute(
            "SELECT * FROM documents ORDER BY created_at DESC, title"
        ).fetchall()
        return [row_to_document(row) for row in rows]

    def delete_document(self, document_id: str) -> bool:
        with self._conn:
            cursor = self._conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return cursor.rowcount > 0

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
                verified=bool(row["verified"]),
                confidence=float(row["confidence"]),
            )
            for row in rows
        ]

    def list_pages(self, document_id: str) -> list[PageRow]:
        """Trang của tài liệu: nguồn, số ký tự, confidence (nếu OCR)."""
        rows = self._conn.execute(
            "SELECT page_no, source, chars, confidence FROM pages "
            "WHERE document_id = ? ORDER BY page_no",
            (document_id,),
        ).fetchall()
        return [
            PageRow(
                page_no=row["page_no"],
                source=row["source"],
                chars=row["chars"],
                confidence=row["confidence"],
            )
            for row in rows
        ]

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
                verified=bool(row["verified"]),
                confidence=float(row["confidence"]),
            )
            for row in rows
        ]
        vectors = np.stack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows]).astype(
            np.float32, copy=False
        )
        return chunks, vectors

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
