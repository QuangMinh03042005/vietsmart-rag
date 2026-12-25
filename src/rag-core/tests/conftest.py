"""Fixture cho test API: DB tạm, embedder giả, PDF giả."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag_core.api.main import create_app
from rag_core.config import Settings, get_settings
from rag_core.readers.base import PageText


class FakeEmbedder:
    """Vector hoá theo histogram ký tự — đủ để test luồng, không cần model."""

    dimension = 8

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for index, _ in enumerate(text):
                vectors[row, index % self.dimension] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype(np.float32)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return replace(
        get_settings(),
        data_dir=tmp_path,
        md_dir=tmp_path / "md",
        pdf_dir=tmp_path / "pdfs",
        chunks_dir=tmp_path / "chunks",
        embedding_cache=tmp_path / "embeddings.npz",
        db_path=tmp_path / "rag.db",
        pages_dir=tmp_path / "pages",
        api_key="",
    )


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    embedder = FakeEmbedder()
    monkeypatch.setattr("rag_core.search.embedder.get_embedder", lambda: embedder)
    return embedder


@pytest.fixture
def client(
    settings: Settings, fake_embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    monkeypatch.setattr(
        "rag_core.storage.ingest.read_document_pages",
        lambda path, **kwargs: [
            PageText(
                page_no=1,
                markdown="# Điều 1. Phạm vi điều chỉnh\nNội dung bảo vệ bí mật nhà nước.",
            )
        ],
    )
    # rag.py đọc ngưỡng từ get_settings toàn cục -> cho test dùng Settings tạm
    monkeypatch.setattr(
        "rag_core.answer.rag.get_settings",
        lambda: replace(settings, answer_min_dense=0.0, max_context_chars=4000),
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client
