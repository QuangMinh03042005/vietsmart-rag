"""Test prompt, từ chối và citation của tầng answer (không gọi LLM thật)."""

import logging
from collections.abc import Iterator, Sequence

import numpy as np
import pytest

from rag_core.answer import llm, rag
from rag_core.chunking.chunker import Chunk


class _FixedEmbedder:
    dimension = 2

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


def _chunks() -> tuple[list[Chunk], np.ndarray]:
    chunks = [
        Chunk(
            ordinal=0,
            text="Điều 16. Thời hạn bảo vệ bí mật nhà nước",
            page_from=16,
            page_to=16,
            section_path="Chương II > Điều 16",
            document="Quy chế",
        ),
        Chunk(
            ordinal=1,
            text="Điều 17. Gia hạn thời hạn bảo vệ",
            page_from=16,
            page_to=17,
            section_path="Chương II > Điều 17",
            document="Quy chế",
        ),
    ]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    return chunks, vectors


def _weak_corpus() -> tuple[list[Chunk], np.ndarray]:
    chunks, _ = _chunks()
    vectors = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    return chunks, vectors


def test_build_prompt_contains_numbered_context() -> None:
    chunks, vectors = _chunks()
    hits = rag.retrieve("thời hạn bảo vệ", chunks, vectors, 2, _FixedEmbedder())

    messages = rag.build_prompt("thời hạn bảo vệ", hits, 4000)

    assert messages[0]["role"] == "system"
    assert "NGỮ CẢNH" in messages[1]["content"]
    assert "[1] (Quy chế | Chương II > Điều 16 | tr.16-16)" in messages[1]["content"]
    assert "CÂU HỎI: thời hạn bảo vệ" in messages[1]["content"]


def test_answer_returns_text_and_citations() -> None:
    chunks, vectors = _chunks()
    result = rag.answer(
        "thời hạn bảo vệ",
        chunks,
        vectors,
        embedder=_FixedEmbedder(),
        chat_fn=lambda messages: "Theo Điều 16 [1], thời hạn là 10 năm.",
    )

    assert result.refused is False
    assert result.reason is None
    assert result.citations[0].index == 1
    assert result.citations[0].document == "Quy chế"
    assert result.citations[0].page_from == 16


def test_answer_refuses_before_calling_llm_when_weak() -> None:
    chunks, vectors = _weak_corpus()
    calls: list[list[dict[str, str]]] = []

    result = rag.answer(
        "câu hỏi",
        chunks,
        vectors,
        embedder=_FixedEmbedder(),
        chat_fn=lambda messages: calls.append(messages) or "x",
    )

    assert result.refused is True
    assert result.reason == "weak_match"
    assert calls == []
    assert result.text == rag.NO_ANSWER_TEXT


def test_answer_refuses_when_no_hits() -> None:
    result = rag.answer(
        "câu hỏi",
        [],
        np.zeros((0, 2), dtype=np.float32),
        embedder=_FixedEmbedder(),
    )

    assert result.refused is True
    assert result.reason == "no_hits"


def test_answer_refuses_on_llm_marker() -> None:
    chunks, vectors = _chunks()
    result = rag.answer(
        "câu hỏi",
        chunks,
        vectors,
        embedder=_FixedEmbedder(),
        chat_fn=lambda messages: rag.REFUSAL_MARKER,
    )

    assert result.refused is True
    assert result.reason == "llm_empty"


def test_answer_flags_missing_and_bad_citation() -> None:
    chunks, vectors = _chunks()

    missing = rag.answer(
        "câu hỏi",
        chunks,
        vectors,
        embedder=_FixedEmbedder(),
        chat_fn=lambda messages: "Không có số trích dẫn.",
    )
    bad = rag.answer(
        "câu hỏi",
        chunks,
        vectors,
        embedder=_FixedEmbedder(),
        chat_fn=lambda messages: "Theo [9].",
    )

    assert missing.reason == "no_citation"
    assert bad.reason == "bad_citation"


def test_answer_maps_llm_error_to_refusal() -> None:
    def failing(messages: list[dict[str, str]]) -> str:
        raise llm.LlmError("không kết nối được")

    chunks, vectors = _chunks()
    result = rag.answer("câu hỏi", chunks, vectors, embedder=_FixedEmbedder(), chat_fn=failing)

    assert result.refused is True
    assert result.reason == "llm_error"


def test_answer_stream_yields_citations_then_deltas() -> None:
    chunks, vectors = _chunks()
    events = list(
        rag.answer_stream(
            "thời hạn bảo vệ",
            chunks,
            vectors,
            embedder=_FixedEmbedder(),
            stream_fn=lambda messages: iter(["Điều 16. Thời hạn", " là 10 năm [1]."]),
        )
    )

    assert events[0]["type"] == "citations"
    text = "".join(event["text"] for event in events if event["type"] == "delta")
    assert text == "Điều 16. Thời hạn là 10 năm [1]."
    assert events[-1] == {"type": "done", "refused": False, "reason": None}


def test_answer_stream_suppresses_refusal_marker() -> None:
    chunks, vectors = _chunks()
    events = list(
        rag.answer_stream(
            "câu hỏi",
            chunks,
            vectors,
            embedder=_FixedEmbedder(),
            stream_fn=lambda messages: iter(["KHÔNG_TÌ", "M_THẤY"]),
        )
    )

    assert [event["type"] for event in events] == ["citations", "done"]
    assert events[-1]["refused"] is True
    assert events[-1]["reason"] == "llm_empty"


def test_answer_stream_refuses_weak_before_llm() -> None:
    chunks, vectors = _weak_corpus()
    events = list(
        rag.answer_stream(
            "câu hỏi",
            chunks,
            vectors,
            embedder=_FixedEmbedder(),
            stream_fn=lambda messages: pytest.fail("không được gọi LLM"),
        )
    )

    assert events[-1]["refused"] is True
    assert events[-1]["reason"] == "weak_match"


def test_citation_problem_ignores_year_like_brackets() -> None:
    assert rag.citation_problem("Quy định ban hành năm [2016].", 2) == "no_citation"
    assert rag.citation_problem("Theo [1], ban hành năm [2016].", 2) is None


def test_answer_logs_refusal(caplog: pytest.LogCaptureFixture) -> None:
    chunks, vectors = _weak_corpus()
    with caplog.at_level(logging.INFO):
        rag.answer("câu hỏi", chunks, vectors, embedder=_FixedEmbedder())

    assert "refused=True reason=weak_match" in caplog.text


class _FixedReranker:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return self.scores[: len(texts)]


def test_answer_with_reranker_uses_max_dense_for_weak_gate() -> None:
    chunks, vectors = _chunks()
    result = rag.answer(
        "thời hạn bảo vệ",
        chunks,
        vectors,
        embedder=_FixedEmbedder(),
        reranker=_FixedReranker([0.0, 1.0]),
        chat_fn=lambda messages: "Theo Điều 17 [1].",
    )
    assert result.refused is False
    assert result.hits[0].chunk.ordinal == 1
    assert result.hits[0].score_rerank == 1.0
    assert result.hits[0].weak_match is False


def test_answer_refuses_when_below_min_rerank() -> None:
    chunks, vectors = _chunks()
    calls: list[list[dict[str, str]]] = []
    result = rag.answer(
        "thời hạn bảo vệ",
        chunks,
        vectors,
        embedder=_FixedEmbedder(),
        reranker=_FixedReranker([0.1, 0.2]),
        min_rerank=0.5,
        chat_fn=lambda messages: calls.append(messages) or "x [1]",
    )
    assert result.refused is True
    assert result.reason == "weak_match"
    assert calls == []


def test_answer_stream_emits_error_event_on_llm_failure() -> None:
    chunks, vectors = _chunks()

    def failing(messages: list[dict[str, str]]) -> Iterator[str]:
        raise llm.LlmError("không kết nối được")

    events = list(
        rag.answer_stream(
            "thời hạn bảo vệ",
            chunks,
            vectors,
            embedder=_FixedEmbedder(),
            stream_fn=failing,
        )
    )
    assert [event["type"] for event in events] == ["citations", "error", "done"]
    assert events[1]["message"] == rag.LLM_ERROR_TEXT
    assert events[-1] == {"type": "done", "refused": True, "reason": "llm_error"}


def test_cited_indices_ignores_year_like_brackets() -> None:
    assert rag.cited_indices("Theo [1] năm [2016] và [3].") == [1, 3]


def test_answer_uses_rewritten_query_and_history_in_prompt() -> None:
    from rag_core.answer.history import HistoryTurn

    chunks, vectors = _chunks()
    seen_prompt: list[dict[str, str]] = []
    history = [HistoryTurn("user", "Quy chế áp dụng cho ai?")]

    result = rag.answer(
        "Còn thời hạn bảo vệ?",
        chunks,
        vectors,
        history=history,
        embedder=_FixedEmbedder(),
        rewrite_fn=lambda messages: "Thời hạn bảo vệ bí mật nhà nước là bao lâu?",
        chat_fn=lambda messages: seen_prompt.extend(messages) or "Theo Điều 17 [1].",
    )
    assert result.refused is False
    assert result.rewritten_question == "Thời hạn bảo vệ bí mật nhà nước là bao lâu?"
    assert "LỊCH SỬ HỘI THOẠI" in seen_prompt[-1]["content"]


def test_answer_stream_emits_rewritten_question() -> None:
    from rag_core.answer.history import HistoryTurn

    chunks, vectors = _chunks()
    events = list(
        rag.answer_stream(
            "Còn thời hạn?",
            chunks,
            vectors,
            history=[HistoryTurn("user", "Quy chế bí mật nhà nước")],
            embedder=_FixedEmbedder(),
            rewrite_fn=lambda messages: "Thời hạn bảo vệ bí mật nhà nước",
            stream_fn=lambda messages: iter(["Theo [1]."]),
        )
    )
    assert events[0]["type"] == "citations"
    assert events[0]["rewritten_question"] == "Thời hạn bảo vệ bí mật nhà nước"
    assert events[-1]["refused"] is False
