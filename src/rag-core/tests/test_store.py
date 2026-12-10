"""Test Store SQLite: roundtrip, dedupe, cascade, compat."""

from pathlib import Path

import numpy as np
import pytest

from rag_core.chunker import Chunk
from rag_core.models import NewDocument
from rag_core.schema import PIPELINE_VERSION
from rag_core.store import Store


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            ordinal=0,
            text="Điều 1. Phạm vi điều chỉnh",
            page_from=1,
            page_to=1,
            section_path="Chương I > Điều 1",
            document="Quy chế",
        ),
        Chunk(
            ordinal=1,
            text="Điều 2. Đối tượng điều chỉnh",
            page_from=1,
            page_to=2,
            section_path="Chương I > Điều 2",
            document="Quy chế",
        ),
    ]


def _vectors(dim: int = 4) -> np.ndarray:
    return np.tile(np.eye(dim, dtype=np.float32)[0], (2, 1))


def _document(sha: str = "abc123") -> NewDocument:
    return NewDocument(
        sha256=sha,
        filename="quy-che.pdf",
        title="Quy chế",
        page_count=5,
        char_count=5000,
        metadata={"doc_number": "6656"},
    )


def _store(tmp_path: Path) -> Store:
    return Store(tmp_path / "rag.db")


def test_add_and_load_roundtrip(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        document_id = store.add_document(
            _document(), _chunks(), _vectors(), embedding_model="BAAI/bge-m3"
        )
        chunks, vectors = store.load_corpus()

    assert len(chunks) == 2
    assert [chunk.ordinal for chunk in chunks] == [0, 1]
    assert {chunk.document for chunk in chunks} == {"Quy chế"}
    assert {chunk.document_id for chunk in chunks} == {document_id}
    assert chunks[1].page_from == 1
    assert chunks[1].page_to == 2
    assert vectors.shape == (2, 4)
    assert np.allclose(vectors[0], _vectors()[0])


def test_duplicate_sha_returns_existing(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        first = store.add_document(_document(), _chunks(), _vectors(), embedding_model="m")
        second = store.add_document(_document(), _chunks(), _vectors(), embedding_model="m")

        assert second == first
        assert len(store.list_documents()) == 1
        assert len(store.load_corpus()[0]) == 2


def test_force_replaces_document(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        first = store.add_document(_document(), _chunks(), _vectors(), embedding_model="m")
        second = store.add_document(
            _document(), _chunks()[:1], _vectors()[:1], embedding_model="m", force=True
        )
        stats = store.stats()

    assert second != first
    assert stats.documents == 1
    assert stats.chunks == 1


def test_delete_cascades(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        document_id = store.add_document(_document(), _chunks(), _vectors(), embedding_model="m")
        assert store.delete_document(document_id) is True

        chunks, vectors = store.load_corpus()
        assert chunks == []
        assert vectors.shape == (0, 0)
        assert store.stats().chunks == 0
        assert store.count_orphans() == 0
        assert store.delete_document(document_id) is False


def test_list_documents_keeps_metadata(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        store.add_document(_document(), _chunks(), _vectors(), embedding_model="m")
        documents = store.list_documents()

    assert len(documents) == 1
    assert '"doc_number": "6656"' in documents[0].metadata_json
    assert documents[0].pipeline_version == PIPELINE_VERSION
    assert documents[0].status == "ready"


def test_check_compat_detects_model_change(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        store.add_document(_document(), _chunks(), _vectors(), embedding_model="model-a")

        assert store.check_compat("model-a") == []
        mismatches = store.check_compat("model-b")

    assert len(mismatches) == 1
    assert "model model-a" in mismatches[0]


def test_schema_init_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "rag.db"
    Store(path).close()
    with Store(path) as store:
        version = store._conn.execute("PRAGMA user_version").fetchone()[0]
        assert version == 1


def test_rejects_chunk_vector_mismatch(tmp_path: Path) -> None:
    with _store(tmp_path) as store, pytest.raises(ValueError, match="khác số vector"):
        store.add_document(_document(), _chunks(), _vectors()[:1], embedding_model="m")


def test_load_corpus_rejects_mixed_dimensions(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        store.add_document(_document("a"), _chunks(), _vectors(4), embedding_model="m")
        store.add_document(_document("b"), _chunks(), _vectors(8), embedding_model="m")

        with pytest.raises(ValueError, match="nhiều số chiều"):
            store.load_corpus()
