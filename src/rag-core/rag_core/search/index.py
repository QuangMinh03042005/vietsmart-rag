"""Tìm kiếm hybrid: BM25 tự viết + cosine + RRF.

Chi tiết công thức và cách chỉnh: docs/rag-core/search.md
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rag_core.chunking.chunker import Chunk
from rag_core.text import tokenize

BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
DENSE_WEIGHT = 1.0
BM25_WEIGHT = 0.5
# Trùng mặc định answer_min_dense: 0.5 giữ false abstain thấp; xem bảng quét ngưỡng trong
# docs/rag-core/eval.md mục 4.1.
WEAK_MATCH_DENSE = 0.5
_CANDIDATE_FACTOR = 4


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    rank: int
    score_dense: float
    score_bm25: float
    score_fused: float
    weak_match: bool
    score_rerank: float | None = None


class ChunkIndex:
    """Chỉ mục trong RAM: ma trận vector + thống kê BM25."""

    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"Số chunk ({len(chunks)}) khác số vector ({len(vectors)})")
        self._chunks = list(chunks)
        self._vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._term_freqs = [Counter(tokenize(chunk.text)) for chunk in self._chunks]
        self._lengths = np.array([len(tf) for tf in self._term_freqs], dtype=np.float32)
        self._avg_length = float(self._lengths.mean()) if self._chunks else 0.0
        doc_freq: Counter[str] = Counter()
        for term_freq in self._term_freqs:
            doc_freq.update(term_freq.keys())
        total = len(self._chunks)
        self._idf = {
            term: math.log(1 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def __len__(self) -> int:
        return len(self._chunks)

    def dense_scores(self, query_vector: np.ndarray) -> np.ndarray:
        """Cosine similarity, vector đã chuẩn hoá nên chỉ là dot product."""
        query = np.asarray(query_vector, dtype=np.float32)
        return self._vectors @ query

    def bm25_scores(self, query: str) -> np.ndarray:
        """Điểm BM25 cho từng chunk với các token không dấu của query."""
        scores = np.zeros(len(self._chunks), dtype=np.float32)
        if not self._chunks:
            return scores
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = np.array([freq.get(term, 0) for freq in self._term_freqs], dtype=np.float32)
            norm = BM25_K1 * (1 - BM25_B + BM25_B * self._lengths / self._avg_length)
            scores += idf * tf * (BM25_K1 + 1) / (tf + norm)
        return scores

    def _matching_indices(
        self,
        tags: Sequence[str],
        tag_mode: str,
        document_ids: Sequence[str],
    ) -> list[int] | None:
        wanted_tags = {tag.strip() for tag in tags if tag.strip()}
        wanted_docs = {doc_id.strip() for doc_id in document_ids if doc_id.strip()}
        if not wanted_tags and not wanted_docs:
            return None
        if wanted_tags and tag_mode not in {"any", "all"}:
            raise ValueError(f"tag_mode không hợp lệ: {tag_mode!r} (chỉ nhận 'any' hoặc 'all')")
        matched: list[int] = []
        for idx, chunk in enumerate(self._chunks):
            if wanted_docs and chunk.document_id not in wanted_docs:
                continue
            if wanted_tags:
                ok = (
                    wanted_tags.issubset(chunk.tags)
                    if tag_mode == "all"
                    else any(tag in wanted_tags for tag in chunk.tags)
                )
                if not ok:
                    continue
            matched.append(idx)
        return matched

    def search(
        self,
        query: str,
        query_vector: np.ndarray,
        *,
        top_k: int = 8,
        dense_weight: float = DENSE_WEIGHT,
        bm25_weight: float = BM25_WEIGHT,
        tags: Sequence[str] = (),
        tag_mode: str = "any",
        document_ids: Sequence[str] = (),
    ) -> list[SearchHit]:
        """Hợp nhất dense + BM25 bằng RRF, tuỳ chọn lọc tài liệu và nhãn trước khi xếp hạng."""
        if not self._chunks:
            return []
        allowed = self._matching_indices(tags, tag_mode, document_ids)
        if allowed is not None and not allowed:
            return []
        dense = self.dense_scores(query_vector)
        lexical = self.bm25_scores(query)
        limit = max(top_k * _CANDIDATE_FACTOR, top_k)
        if allowed is None:
            dense_order = np.argsort(-dense)[:limit]
            lexical_order = np.argsort(-lexical)[:limit]
        else:
            pool = np.asarray(allowed, dtype=np.intp)
            dense_order = pool[np.argsort(-dense[pool])[:limit]]
            lexical_order = pool[np.argsort(-lexical[pool])[:limit]]

        fused: dict[int, float] = {}
        for rank, idx in enumerate(dense_order, start=1):
            fused[int(idx)] = fused.get(int(idx), 0.0) + dense_weight / (RRF_K + rank)
        for rank, idx in enumerate(lexical_order, start=1):
            if lexical[idx] <= 0:
                continue
            fused[int(idx)] = fused.get(int(idx), 0.0) + bm25_weight / (RRF_K + rank)

        ordered = sorted(fused.items(), key=lambda item: (-item[1], -dense[item[0]]))[:top_k]
        return [
            SearchHit(
                chunk=self._chunks[idx],
                rank=rank,
                score_dense=float(dense[idx]),
                score_bm25=float(lexical[idx]),
                score_fused=float(score),
                weak_match=bool(dense[idx] < WEAK_MATCH_DENSE),
            )
            for rank, (idx, score) in enumerate(ordered, start=1)
        ]
