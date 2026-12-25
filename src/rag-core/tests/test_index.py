"""Test BM25, cosine và RRF."""

import numpy as np
import pytest

from rag_core.chunking.chunker import Chunk
from rag_core.search.index import WEAK_MATCH_DENSE, ChunkIndex


def _chunk(ordinal: int, text: str) -> Chunk:
    return Chunk(
        ordinal=ordinal,
        text=text,
        page_from=1,
        page_to=1,
        section_path=f"Điều {ordinal + 1}",
    )


def _unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_bm25_ranks_exact_term_first() -> None:
    chunks = [
        _chunk(0, "Bảo vệ bí mật nhà nước trên địa bàn Thành phố"),
        _chunk(1, "Thủ tục xử lý hồ sơ hành chính"),
    ]
    index = ChunkIndex(chunks, np.stack([_unit(1, 0), _unit(0, 1)]))

    scores = index.bm25_scores("bí mật")

    assert scores[0] > 0
    assert scores[1] == 0


def test_bm25_ignores_token_not_in_corpus() -> None:
    chunks = [_chunk(0, "Quy chế bảo vệ bí mật nhà nước")]
    index = ChunkIndex(chunks, np.stack([_unit(1, 0, 0)]))

    assert np.all(index.bm25_scores("blockchain") == 0)


def test_bm25_is_diacritic_insensitive() -> None:
    chunks = [_chunk(0, "Quy chế bảo vệ bí mật nhà nước")]
    index = ChunkIndex(chunks, np.stack([_unit(1, 0, 0)]))

    assert index.bm25_scores("bi mat")[0] == index.bm25_scores("bí mật")[0]


def test_dense_scores_is_dot_product() -> None:
    chunks = [_chunk(0, "a"), _chunk(1, "b")]
    vectors = np.stack([_unit(1, 0), _unit(0, 1)])
    index = ChunkIndex(chunks, vectors)

    scores = index.dense_scores(_unit(1, 1))

    assert np.allclose(scores, [0.7071, 0.7071], atol=1e-3)


def test_search_ranks_chunk_matching_both_signals_first() -> None:
    chunks = [
        _chunk(0, "bí mật nhà nước"),
        _chunk(1, "không liên quan"),
    ]
    index = ChunkIndex(chunks, np.stack([_unit(1, 0), _unit(0, 1)]))

    hits = index.search("bí mật", _unit(1, 0), top_k=2)

    assert {hit.chunk.ordinal for hit in hits} == {0, 1}
    assert hits[0].chunk.ordinal == 0
    assert hits[0].score_dense > 0
    assert hits[0].score_bm25 > 0


def test_dense_signal_has_higher_weight_at_equal_rank() -> None:
    chunks = [_chunk(i, "thủ tục hành chính") for i in range(10)]
    chunks[9] = _chunk(9, "bí mật nhà nước")
    vectors = np.stack([_unit(1, 0.1 * i) for i in range(10)])
    index = ChunkIndex(chunks, vectors)

    hits = index.search("bí mật", _unit(1, 0), top_k=1)

    assert hits[0].chunk.ordinal == 0  # dense 1.0 thắng bm25 0.7 ở cùng hạng
    assert hits[0].score_dense > 0.99
    assert hits[0].score_bm25 == 0


def test_search_marks_weak_match_when_dense_is_low() -> None:
    chunks = [_chunk(0, "hoàn toàn khác")]
    index = ChunkIndex(chunks, np.stack([_unit(0, 1)]))

    hits = index.search("xyz", _unit(1, 0), top_k=1)

    assert hits[0].score_dense < WEAK_MATCH_DENSE
    assert hits[0].weak_match is True


def test_search_returns_empty_without_chunks() -> None:
    index = ChunkIndex([], np.zeros((0, 4), dtype=np.float32))

    assert index.search("bí mật", np.zeros(4, dtype=np.float32)) == []


def test_index_rejects_mismatched_vector_count() -> None:
    with pytest.raises(ValueError, match="khác số vector"):
        ChunkIndex([_chunk(0, "a")], np.zeros((2, 4), dtype=np.float32))


def test_search_limits_top_k() -> None:
    chunks = [_chunk(i, f"chunk {i}") for i in range(10)]
    vectors = np.stack([_unit(1, i) for i in range(10)])
    index = ChunkIndex(chunks, vectors)

    assert len(index.search("chunk", _unit(1, 0), top_k=3)) == 3


def test_search_filters_by_tags_any_and_all() -> None:
    chunks = [
        Chunk(0, "quy định chung", 1, 1, "Điều 1", tags=("phap_luat_hanh_chinh",)),
        Chunk(
            1,
            "mức phạt tiền vi phạm",
            1,
            1,
            "Điều 2",
            tags=("phap_luat_hanh_chinh", "che_tai_xu_phat"),
        ),
        Chunk(2, "khám chữa bệnh", 1, 1, "Điều 3", tags=("y_te_suc_khoe",)),
    ]
    vectors = np.stack([_unit(1, 0), _unit(0, 1), _unit(1, 0)])
    index = ChunkIndex(chunks, vectors)

    hits_any = index.search("vi phạm", _unit(1, 0), top_k=2, tags=("che_tai_xu_phat",))
    assert [h.chunk.ordinal for h in hits_any] == [1]

    hits_or = index.search(
        "quy định", _unit(1, 0), top_k=5, tags=("che_tai_xu_phat", "y_te_suc_khoe"), tag_mode="any"
    )
    assert {h.chunk.ordinal for h in hits_or} == {1, 2}

    hits_and = index.search(
        "quy định",
        _unit(1, 0),
        top_k=5,
        tags=("phap_luat_hanh_chinh", "che_tai_xu_phat"),
        tag_mode="all",
    )
    assert [h.chunk.ordinal for h in hits_and] == [1]

    assert index.search("quy định", _unit(1, 0), top_k=5, tags=("khong_ton_tai",)) == []


def test_search_filters_by_document_ids_and_tags() -> None:
    chunks = [
        Chunk(0, "quy định", 1, 1, "Điều 1", document_id="d1", tags=("phap_luat_hanh_chinh",)),
        Chunk(1, "phạt tiền", 1, 1, "Điều 2", document_id="d1", tags=("che_tai_xu_phat",)),
        Chunk(2, "phạt tiền", 1, 1, "Điều 3", document_id="d2", tags=("che_tai_xu_phat",)),
    ]
    vectors = np.stack([_unit(1, 0), _unit(0, 1), _unit(1, 0)])
    index = ChunkIndex(chunks, vectors)

    doc_hits = index.search("phạt tiền", _unit(1, 0), top_k=5, document_ids=("d1",))
    assert {h.chunk.ordinal for h in doc_hits} == {0, 1}

    both_hits = index.search(
        "phạt tiền",
        _unit(1, 0),
        top_k=5,
        document_ids=("d1",),
        tags=("che_tai_xu_phat",),
    )
    assert [h.chunk.ordinal for h in both_hits] == [1]

    assert index.search("phạt tiền", _unit(1, 0), top_k=5, document_ids=("missing",)) == []
