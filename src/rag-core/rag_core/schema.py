"""DDL và phiên bản schema SQLite.

Chi tiết: docs/rag-core/store.md
"""

SCHEMA_VERSION = 1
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
    )
]
