"""Test glue của CLI: chọn PDF và nạp corpus từ DB."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rag_core.chunking.chunker import Chunk
from rag_core.cli.commands import collect_documents, load_corpus
from rag_core.config import get_settings
from rag_core.storage.models import NewDocument
from rag_core.storage.store import Store


def test_collect_documents_from_directory(tmp_path: Path) -> None:
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1")
    (tmp_path / "b.pdf").write_bytes(b"%PDF-1")
    (tmp_path / "c.txt").write_text("x", encoding="utf-8")
    (tmp_path / "d.xyz").write_text("x", encoding="utf-8")

    assert [path.name for path in collect_documents(tmp_path)] == ["a.pdf", "b.pdf", "c.txt"]


def test_collect_documents_single_file(tmp_path: Path) -> None:
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1")

    assert collect_documents(pdf) == [pdf]


def test_collect_documents_empty_directory_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Không tìm thấy tài liệu"):
        collect_documents(tmp_path)


def test_load_corpus_without_db_exits(tmp_path: Path) -> None:
    settings = replace(get_settings(), db_path=tmp_path / "missing.db")

    with pytest.raises(SystemExit, match="rag-core --ingest"):
        load_corpus(settings)


def test_load_corpus_reads_chunks(tmp_path: Path) -> None:
    settings = replace(get_settings(), db_path=tmp_path / "rag.db")
    chunk = Chunk(
        ordinal=0,
        text="Điều 1. Phạm vi",
        page_from=1,
        page_to=1,
        section_path="Điều 1",
        document="Quy chế",
    )
    with Store(settings.db_path) as store:
        store.add_document(
            NewDocument(
                sha256="a",
                filename="a.pdf",
                title="Quy chế",
                page_count=1,
                char_count=10,
            ),
            [chunk],
            np.ones((1, 4), dtype=np.float32),
            embedding_model=settings.embed_model,
        )

    chunks, vectors = load_corpus(settings)

    assert [item.text for item in chunks] == ["Điều 1. Phạm vi"]
    assert vectors.shape == (1, 4)
