"""Test cache vector theo hash nội dung."""

from pathlib import Path

import numpy as np

from rag_core.search.embedcache import load_or_embed, text_key


class _FakeEmbedder:
    dimension = 3

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.array([[float(len(text)), 1.0, 0.0] for text in texts], dtype=np.float32)


def test_load_or_embed_reuses_cache(tmp_path: Path) -> None:
    embedder = _FakeEmbedder()
    cache = tmp_path / "embeddings.npz"

    first = load_or_embed(["một", "hai"], cache, embedder)
    second = load_or_embed(["một", "hai", "một"], cache, embedder)

    assert len(embedder.calls) == 1
    assert first.shape == (2, 3)
    assert second.shape == (3, 3)
    assert np.array_equal(second[0], second[2])


def test_load_or_embed_only_embeds_missing_text(tmp_path: Path) -> None:
    embedder = _FakeEmbedder()
    cache = tmp_path / "embeddings.npz"

    load_or_embed(["một"], cache, embedder)
    load_or_embed(["một", "hai"], cache, embedder)

    assert embedder.calls[1] == ["hai"]


def test_corrupted_cache_is_ignored(tmp_path: Path) -> None:
    embedder = _FakeEmbedder()
    cache = tmp_path / "embeddings.npz"
    cache.write_text("không phải npz", encoding="utf-8")

    vectors = load_or_embed(["một"], cache, embedder)

    assert vectors.shape == (1, 3)
    assert embedder.calls == [["một"]]


def test_text_key_is_stable_and_short() -> None:
    assert text_key("Quy chế") == text_key("Quy chế")
    assert text_key("Quy chế") != text_key("Quy chế ")
    assert len(text_key("Quy chế")) == 16


def test_cache_with_other_dimension_is_discarded(tmp_path: Path) -> None:
    embedder = _FakeEmbedder()
    cache = tmp_path / "embeddings.npz"
    np.savez(
        cache,
        keys=np.array(["abc"]),
        vectors=np.zeros((1, 8), dtype=np.float32),
    )

    vectors = load_or_embed(["một"], cache, embedder)

    assert vectors.shape == (1, 3)
    assert embedder.calls == [["một"]]
