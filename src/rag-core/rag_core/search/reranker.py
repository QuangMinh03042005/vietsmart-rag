"""Reranker CrossEncoder tuỳ chọn cho ứng viên RRF.
Chi tiết cấu hình và cách đo: docs/rag-core/search.md
"""

import logging
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
from typing import Protocol

import numpy as np

from rag_core.chunking.chunker import build_embed_text
from rag_core.config import Settings, get_settings
from rag_core.search.index import BM25_WEIGHT, DENSE_WEIGHT, WEAK_MATCH_DENSE, ChunkIndex, SearchHit

logger = logging.getLogger(__name__)


class RerankerError(RuntimeError):
    """Không nạp được model reranker hoặc điểm trả về sai định dạng."""


class RerankerLike(Protocol):
    """Giao diện tối thiểu để inject reranker giả trong test."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Trả điểm liên quan query-text cùng thứ tự với texts."""
        ...


class CrossEncoderReranker:
    """Nạp CrossEncoder lazy và chấm điểm từng cặp (query, chunk)."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(model_name, device=device)
        except Exception as exc:
            raise RerankerError(f"Không nạp được reranker {model_name!r}: {exc}") from exc
        self.model_name = model_name

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(query, text) for text in texts]
        try:
            raw = self._model.predict(pairs)
        except Exception as exc:
            raise RerankerError(f"Reranker {self.model_name!r} lỗi khi chấm điểm: {exc}") from exc
        values = np.asarray(raw, dtype=np.float32).reshape(-1)
        if len(values) != len(texts):
            raise RerankerError(f"Reranker trả {len(values)} điểm cho {len(texts)} ứng viên")
        return [float(value) for value in values]


@lru_cache(maxsize=2)
def _load_reranker(model_name: str, device: str) -> RerankerLike:
    logger.info("nạp reranker model=%s device=%s", model_name, device)
    return CrossEncoderReranker(model_name, device=device)


def is_weak_hit(hit: SearchHit, threshold: float, rerank_threshold: float | None) -> bool:
    """Cờ weak_match của hit; ngưỡng rerank chỉ áp dụng khi có score_rerank."""
    if hit.weak_match:
        return True
    if hit.score_rerank is None and hit.score_dense < threshold:
        return True
    return (
        rerank_threshold is not None
        and hit.score_rerank is not None
        and hit.score_rerank < rerank_threshold
    )


def get_reranker(settings: Settings | None = None) -> RerankerLike | None:
    """Trả singleton reranker nếu RAGCORE_RERANK_MODEL được đặt."""
    resolved = settings or get_settings()
    if not resolved.rerank_model:
        return None
    return _load_reranker(resolved.rerank_model, resolved.embed_device)


def apply_rerank(
    query: str,
    hits: Sequence[SearchHit],
    *,
    top_k: int,
    reranker: RerankerLike,
    weak_threshold: float = WEAK_MATCH_DENSE,
) -> list[SearchHit]:
    """Chấm điểm lại ứng viên, sắp theo score_rerank rồi cắt top_k."""
    if not hits:
        return []
    texts = [build_embed_text(hit.chunk, hit.chunk.document) for hit in hits]
    scores = reranker.score(query, texts)
    if len(scores) != len(hits):
        raise RerankerError(f"Reranker trả {len(scores)} điểm cho {len(hits)} ứng viên")
    top_dense = max(hit.score_dense for hit in hits)
    weak = bool(top_dense < weak_threshold)
    ranked = sorted(
        zip(hits, scores, strict=True),
        key=lambda pair: (-pair[1], -pair[0].score_fused, pair[0].rank),
    )[:top_k]
    return [
        replace(hit, rank=rank, score_rerank=float(score), weak_match=weak)
        for rank, (hit, score) in enumerate(ranked, start=1)
    ]


def search_with_rerank(
    index: ChunkIndex,
    query: str,
    query_vector: np.ndarray,
    *,
    top_k: int,
    dense_weight: float = DENSE_WEIGHT,
    bm25_weight: float = BM25_WEIGHT,
    reranker: RerankerLike | None = None,
    candidate_k: int | None = None,
    weak_threshold: float = WEAK_MATCH_DENSE,
    tags: Sequence[str] = (),
    tag_mode: str = "any",
    document_ids: Sequence[str] = (),
) -> list[SearchHit]:
    """Chạy hybrid search; nếu có reranker thì lấy candidate_k ứng viên rồi rerank."""
    if reranker is None:
        return index.search(
            query,
            query_vector,
            top_k=top_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            tags=tags,
            tag_mode=tag_mode,
            document_ids=document_ids,
        )
    limit = candidate_k or max(top_k, get_settings().rerank_top_n)
    hits = index.search(
        query,
        query_vector,
        top_k=max(top_k, limit),
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
        tags=tags,
        tag_mode=tag_mode,
        document_ids=document_ids,
    )
    return apply_rerank(query, hits, top_k=top_k, reranker=reranker, weak_threshold=weak_threshold)
