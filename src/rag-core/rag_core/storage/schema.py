"""DDL và phiên bản schema SQLite.

Chi tiết: docs/rag-core/store.md
"""

SCHEMA_VERSION = 3
PIPELINE_VERSION = "core-v1"

MIGRATIONS: list[tuple[int, str]] = [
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
    ),
    (
        2,
        """
        ALTER TABLE documents ADD COLUMN kind TEXT NOT NULL DEFAULT 'pdf_text';
        ALTER TABLE documents ADD COLUMN ocr_engine TEXT;
        ALTER TABLE documents ADD COLUMN scan_pages INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE chunks ADD COLUMN verified INTEGER NOT NULL DEFAULT 1;
        ALTER TABLE chunks ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0;

        CREATE TABLE pages (
          document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
          page_no     INTEGER NOT NULL,
          source      TEXT NOT NULL,
          chars       INTEGER NOT NULL,
          confidence  REAL,
          PRIMARY KEY (document_id, page_no)
        );
        """,
    ),
    (
        3,
        """
        ALTER TABLE chunks ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]';
        """,
    ),
]
