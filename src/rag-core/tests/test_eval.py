"""Test load câu hỏi, matching và metric của eval."""

import json
from pathlib import Path

import numpy as np
import pytest

from rag_core.chunking.chunker import Chunk
from rag_core.eval.retrieval import (
    EvalReport,
    Question,
    QuestionResult,
    evaluate,
    is_relevant,
    load_questions,
    save_report,
)
from rag_core.search.index import ChunkIndex, SearchHit


def _hit(document: str, section: str, *, page: int = 1) -> SearchHit:
    chunk = Chunk(
        ordinal=0,
        text="x",
        page_from=page,
        page_to=page,
        section_path=section,
        document=document,
    )
    return SearchHit(
        chunk=chunk,
        rank=1,
        score_dense=0.8,
        score_bm25=1.0,
        score_fused=0.02,
        weak_match=False,
    )


def test_is_relevant_requires_matching_document() -> None:
    question = Question(id="q", question="?", expect_doc="A")

    assert is_relevant(_hit("A", "Điều 1"), question) is True
    assert is_relevant(_hit("B", "Điều 1"), question) is False


def test_is_relevant_matches_section_or_page() -> None:
    by_section = Question(id="q", question="?", expect_doc="A", expect_sections=("Điều 16",))
    by_page = Question(id="q", question="?", expect_doc="A", expect_pages=(5,))

    assert is_relevant(_hit("A", "Chương II > Điều 16. Thời hạn", page=16), by_section)
    assert not is_relevant(_hit("A", "Chương II > Điều 17. Gia hạn", page=16), by_section)
    assert is_relevant(_hit("A", "Mở đầu", page=5), by_page)


def test_metrics_from_known_ranks() -> None:
    q1 = Question(id="q1", question="?", expect_doc="A")
    q2 = Question(id="q2", question="?", expect_doc="A")
    q3 = Question(id="q3", question="?", expect_doc="A")
    q4 = Question(id="q4", question="?", expect_doc="", answerable=False)
    report = EvalReport(
        results=(
            QuestionResult(q1, 1, "", "", 0.8, False),
            QuestionResult(q2, 3, "", "", 0.7, False),
            QuestionResult(q3, None, "", "", 0.2, True),
            QuestionResult(q4, None, "", "", 0.1, True),
        ),
        top_k=5,
        dense_weight=1.0,
        bm25_weight=0.7,
    )

    assert report.recall_at(1) == pytest.approx(1 / 3)
    assert report.recall_at(5) == pytest.approx(2 / 3)
    assert report.mrr() == pytest.approx((1 + 1 / 3) / 3)
    assert report.abstain_rate() == pytest.approx(1.0)
    assert [item.question.id for item in report.misses()] == ["q3"]


def test_load_questions_converts_fields(tmp_path: Path) -> None:
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "question": "Thời hạn?",
                    "expect_doc": "Quy chế",
                    "expect_sections": ["Điều 16"],
                    "expect_pages": [16],
                    "answer_contains": "30 năm",
                    "split": "test",
                    "domain": "legal",
                    "difficulty": "number",
                },
                {"id": "q2", "question": "Ngoài phạm vi?", "answerable": False},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    questions = load_questions(path)

    assert [question.id for question in questions] == ["q1", "q2"]
    assert questions[0].expect_sections == ("Điều 16",)
    assert questions[0].expect_pages == (16,)
    assert questions[0].answer_contains == "30 năm"
    assert questions[0].split == "test"
    assert questions[0].domain == "legal"
    assert questions[0].answerable is True
    assert questions[1].answerable is False


def test_load_questions_rejects_duplicate_id(tmp_path: Path) -> None:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps([{"id": "q1", "question": "a"}, {"id": "q1", "question": "b"}]))
    with pytest.raises(ValueError, match="trùng id"):
        load_questions(path)


def test_load_questions_rejects_missing_field(tmp_path: Path) -> None:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps([{"id": "q1"}]))
    with pytest.raises(ValueError, match="thiếu trường"):
        load_questions(path)


class _FixedEmbedder:
    dimension = 2

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


def test_evaluate_finds_relevant_chunk() -> None:
    chunks = [
        Chunk(
            ordinal=0,
            text="bí mật nhà nước",
            page_from=1,
            page_to=1,
            section_path="Điều 1",
            document="Quy chế",
        ),
        Chunk(
            ordinal=1,
            text="nội dung khác",
            page_from=1,
            page_to=1,
            section_path="Điều 2",
            document="Quy chế",
        ),
    ]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    index = ChunkIndex(chunks, vectors)
    questions = [
        Question(id="q1", question="bí mật", expect_doc="Quy chế", expect_sections=("Điều 1",))
    ]

    report = evaluate(index, _FixedEmbedder(), questions, top_k=2)

    assert report.results[0].rank == 1
    assert report.recall_at(1) == 1.0


def test_save_report_writes_metrics(tmp_path: Path) -> None:
    question = Question(id="q1", question="?", expect_doc="A")
    report = EvalReport(
        results=(QuestionResult(question, 1, "A", "Điều 1", 0.9, False),),
        top_k=5,
        dense_weight=1.0,
        bm25_weight=0.7,
    )
    path = tmp_path / "eval_report.json"

    save_report(report, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["metrics"]["recall_at_1"] == 1.0
    assert payload["results"][0]["rank"] == 1


def test_citation_precision_counts_answer_hits() -> None:
    q1 = Question(id="q1", question="?", expect_doc="A", answer_contains="30 năm")
    q2 = Question(id="q2", question="?", expect_doc="A", answer_contains="20 năm")
    report = EvalReport(
        results=(
            QuestionResult(q1, 1, "", "", 0.8, False, answer_hit=True),
            QuestionResult(q2, 2, "", "", 0.7, False, answer_hit=False),
        ),
        top_k=5,
        dense_weight=1.0,
        bm25_weight=0.5,
    )

    assert report.citation_precision() == 0.5


def test_margin_uses_second_hit_dense() -> None:
    question = Question(id="q1", question="?", expect_doc="A")
    result = QuestionResult(question, 1, "A", "", 0.8, False, top2_dense=0.6)

    assert result.margin == pytest.approx(0.2)


def test_false_abstain_rate_counts_blocked_answerable() -> None:
    answered = Question(id="q1", question="?", expect_doc="A")
    blocked = Question(id="q2", question="?", expect_doc="A")
    missing = Question(id="q3", question="?", expect_doc="A", answerable=False)
    report = EvalReport(
        results=(
            QuestionResult(answered, 1, "A", "", 0.8, False),
            QuestionResult(blocked, 1, "A", "", 0.4, True),
            QuestionResult(missing, None, "", "", 0.3, True),
        ),
        top_k=5,
        dense_weight=1.0,
        bm25_weight=0.5,
    )

    assert report.false_abstain_rate() == pytest.approx(0.5)
    assert report.abstain_rate() == pytest.approx(1.0)
    assert report.abstain_by_category() == {"khac": (1, 1)}
