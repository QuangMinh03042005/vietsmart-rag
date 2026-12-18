"""Test reranker tuỳ chọn và pipeline search có rerank."""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from rag_core.chunking.chunker import Chunk
from rag_core.config import get_settings
from rag_core.search.index import ChunkIndex, SearchHit
from rag_core.search.reranker import (
    RerankerError,
    apply_rerank,
    get_reranker,
    search_with_rerank,
)


class _FixedReranker:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.texts: list[str] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.texts = list(texts)
        return self.scores[: len(texts)]


def _chunk(ordinal: int, text: str, *, document: str = "Quy chế") -> Chunk:
    return Chunk(
        ordinal=ordinal,
        text=text,
        page_from=1,
        page_to=1,
        section_path=f"Điều {ordinal + 1}",
        document=document,
    )


def _hit(ordinal: int, dense: float, fused: float = 0.02) -> SearchHit:
    return SearchHit(
        chunk=_chunk(ordinal, f"chunk {ordinal}"),
        rank=ordinal + 1,
        score_dense=dense,
        score_bm25=0.0,
        score_fused=fused,
        weak_match=dense < 0.5,
    )


def test_apply_rerank_reorders_and_sets_rank() -> None:
    hits = [_hit(0, 0.8, 0.03), _hit(1, 0.4, 0.02), _hit(2, 0.6, 0.01)]
    reranker = _FixedReranker([0.1, 5.0, 2.0])
    ranked = apply_rerank("query", hits, top_k=2, reranker=reranker)
    assert [hit.chunk.ordinal for hit in ranked] == [1, 2]
    assert [hit.rank for hit in ranked] == [1, 2]
    assert ranked[0].score_rerank == 5.0
    assert all(hit.weak_match is False for hit in ranked)
    assert len(reranker.texts) == 3
    assert "Quy chế" in reranker.texts[0]


def test_apply_rerank_weak_uses_max_dense_before_rerank() -> None:
    hits = [_hit(0, 0.4), _hit(1, 0.3)]
    ranked = apply_rerank("query", hits, top_k=1, reranker=_FixedReranker([1.0, 2.0]))
    assert ranked[0].weak_match is True


def test_apply_rerank_rejects_wrong_score_count() -> None:
    with pytest.raises(RerankerError, match="điểm"):
        apply_rerank("query", [_hit(0, 0.8), _hit(1, 0.4)], top_k=1, reranker=_FixedReranker([1.0]))


def test_search_with_rerank_uses_candidate_k() -> None:
    chunks = [_chunk(i, f"chunk {i}") for i in range(5)]
    vectors = np.eye(5, dtype=np.float32)
    index = ChunkIndex(chunks, vectors)
    reranker = _FixedReranker([-1.0, 4.0, 3.0, 2.0])
    hits = search_with_rerank(
        index,
        "chunk",
        vectors[0],
        top_k=2,
        reranker=reranker,
        candidate_k=4,
    )
    assert len(reranker.texts) == 4
    assert len(hits) == 2
    assert hits[0].rank == 1
    assert hits[0].score_rerank == 4.0


def test_get_reranker_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "rag_core.search.reranker.get_settings", lambda: replace(get_settings(), rerank_model="")
    )
    assert get_reranker() is None
