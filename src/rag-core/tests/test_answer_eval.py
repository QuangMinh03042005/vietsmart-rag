"""Test logic answer eval: judge mẫu và tổng hợp metric."""

from rag_core.eval.answer_eval import judge_candidates, parse_verdict, summarize
from rag_core.eval.retrieval import Question


def test_parse_verdict_reads_json_and_falls_back() -> None:
    verdict, reason = parse_verdict('Kết quả: {"verdict":"partial","reason":"thiếu ý"}')
    assert verdict == "partial"
    assert reason == "thiếu ý"
    assert parse_verdict("không phải json")[0] == "unparsed"


def test_judge_candidates_is_deterministic_and_evenly_spaced() -> None:
    questions = [
        Question(id=f"q{i}", question="?", expect_doc="A", answer_contains="x") for i in range(1, 6)
    ]
    rows = {
        q.id: {
            "id": q.id,
            "answerable": True,
            "refused": False,
            "answer_contains": "x",
            "judge": None,
        }
        for q in questions
    }
    rows["q2"]["refused"] = True
    selected = judge_candidates(questions, rows, 3)
    assert [q.id for q in selected] == ["q1", "q4", "q5"]


def test_summarize_computes_answer_metrics() -> None:
    rows: list[dict[str, object]] = [
        {
            "id": "g1",
            "answerable": True,
            "refused": False,
            "reason": None,
            "citations": 2,
            "cited_doc_hit": True,
            "answer_contains": "30 năm",
            "answer_contains_hit": True,
            "judge": "correct",
            "latency_s": 10.0,
        },
        {
            "id": "g2",
            "answerable": True,
            "refused": True,
            "reason": "llm_empty",
            "citations": 0,
            "cited_doc_hit": None,
            "answer_contains": "20 năm",
            "answer_contains_hit": False,
            "judge": None,
            "latency_s": 2.0,
        },
        {
            "id": "u1",
            "answerable": False,
            "category": "cung-chu-de",
            "refused": True,
            "reason": "weak_match",
            "latency_s": 0.5,
        },
    ]
    summary = summarize(rows)
    metrics = summary["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["abstain_recall"] == 1.0
    assert metrics["false_refusal"] == 0.5
    assert metrics["cited_doc_hit"] == 1.0
    assert metrics["answer_contains_rate"] == 0.5
    assert metrics["judge_correct_rate"] == 1.0
    assert metrics["judge_judged"] == 1
    assert metrics["llm_error_rate"] == 0.0
    assert summary["by_category"] == {"cung-chu-de": (1, 1)}
