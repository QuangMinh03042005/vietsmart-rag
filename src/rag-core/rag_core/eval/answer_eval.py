"""Logic đánh giá câu trả lời end-to-end: metric, judge mẫu và tổng hợp.
Chi tiết: docs/rag-core/eval.md
"""

import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import cast

import httpx

from rag_core.answer import llm
from rag_core.answer.rag import Answer, cited_indices
from rag_core.eval.retrieval import Question, is_relevant

_VERDICTS = {"correct", "partial", "incorrect"}
REQUIRED_ROW_KEYS = {"id", "question", "answer", "latency_s", "answerable"}
JUDGE_PROMPT = """Bạn chấm câu trả lời của trợ lý tra cứu tài liệu tiếng Việt.
Câu hỏi: {question}
Đáp án chuẩn (trích từ tài liệu): {expected}
Câu trả lời của trợ lý: {answer}
Chỉ dựa vào đáp án chuẩn, phân loại câu trả lời:
- correct: trả lời đúng và đủ ý (có thể diễn đạt khác đáp án chuẩn)
- partial: đúng một phần hoặc thiếu ý quan trọng
- incorrect: sai, không liên quan hoặc không trả lời
Trả về đúng một JSON: {{"verdict": "correct|partial|incorrect", "reason": "ngắn gọn"}}"""


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Ghi tạm sau mỗi câu để gián đoạn không mất kết quả."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    raw = data.get("rows", []) if isinstance(data, dict) else []
    rows = cast(list[dict[str, object]], raw)
    complete = [row for row in rows if set(row) >= REQUIRED_ROW_KEYS]
    if len(complete) != len(rows):
        print(f"Bỏ {len(rows) - len(complete)} dòng cũ thiếu trường", flush=True)
    return complete


def _normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def parse_verdict(reply: str) -> tuple[str, str]:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and str(data.get("verdict", "")).lower() in _VERDICTS:
            return str(data["verdict"]).lower(), str(data.get("reason", ""))[:200]
    return "unparsed", reply[:200]


def judge(
    question: str,
    expected: str,
    reply_text: str,
    *,
    client: httpx.Client | None = None,
) -> tuple[str, str]:
    prompt = JUDGE_PROMPT.format(question=question, expected=expected, answer=reply_text)
    try:
        reply = llm.chat([{"role": "user", "content": prompt}], client=client)
    except llm.LlmError as exc:
        return "error", str(exc)[:200]
    return parse_verdict(reply)


def answer_row(question: Question, result: Answer, latency: float) -> dict[str, object]:
    cited = cited_indices(result.text) if not result.refused else []
    rank_map = {hit.rank: hit for hit in result.hits}
    cited_relevant = any(
        rank in rank_map and is_relevant(rank_map[rank], question) for rank in cited
    )
    needle = _normalize(question.answer_contains or "")
    contains_hit = bool(needle and needle in _normalize(result.text))
    return {
        "id": question.id,
        "split": question.split,
        "domain": question.domain,
        "difficulty": question.difficulty,
        "category": question.category,
        "answerable": question.answerable,
        "question": question.question,
        "answer_contains": question.answer_contains,
        "refused": result.refused,
        "reason": result.reason,
        "citations": len(result.citations),
        "answer": result.text,
        "answer_chars": len(result.text),
        "latency_s": round(latency, 2),
        "cited_indices": sorted(set(cited)),
        "cited_doc_hit": (
            None if not question.answerable or result.refused else bool(cited_relevant)
        ),
        "answer_contains_hit": (None if not question.answerable or not needle else contains_hit),
        "judge": None,
        "judge_reason": None,
    }


def needs_judge(question: Question, row: dict[str, object]) -> bool:
    return (
        question.answerable
        and not bool(row.get("refused"))
        and bool(row.get("answer_contains"))
        and row.get("judge") not in _VERDICTS
    )


def judge_candidates(
    questions: list[Question],
    by_id: dict[str, dict[str, object]],
    limit: int,
) -> list[Question]:
    """Chọn mẫu judge deterministic trải đều theo thứ tự questions."""
    eligible = [q for q in questions if q.id in by_id and needs_judge(q, by_id[q.id])]
    if limit <= 0 or limit >= len(eligible):
        return eligible
    if limit == 1:
        return [eligible[0]]
    step = (len(eligible) - 1) / (limit - 1)
    indices = sorted({round(index * step) for index in range(limit)})
    return [eligible[index] for index in indices]


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(q * (len(ordered) - 1))))
    return round(ordered[index], 3)


def _by_category(negatives: list[dict[str, object]]) -> dict[str, tuple[int, int]]:
    counts: dict[str, list[int]] = {}
    for row in negatives:
        key = str(row.get("category") or "khac")
        bucket = counts.setdefault(key, [0, 0])
        bucket[0] += int(bool(row.get("refused")))
        bucket[1] += 1
    return {key: (value[0], value[1]) for key, value in sorted(counts.items())}


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    positives = [row for row in rows if bool(row.get("answerable"))]
    negatives = [row for row in rows if not bool(row.get("answerable"))]
    answered = [row for row in positives if not bool(row.get("refused"))]
    judged = [row for row in positives if row.get("judge") in _VERDICTS]
    contains_rows = [row for row in positives if row.get("answer_contains")]
    latencies = [
        float(value) for row in rows if isinstance(value := row.get("latency_s"), (int, float))
    ]
    abstain = _ratio(sum(1 for row in negatives if bool(row.get("refused"))), len(negatives))
    false_refusal = _ratio(sum(1 for row in positives if bool(row.get("refused"))), len(positives))
    citation_rate = _ratio(sum(1 for row in answered if bool(row.get("citations"))), len(answered))
    cited_doc = _ratio(
        sum(1 for row in answered if row.get("cited_doc_hit") is True), len(answered)
    )
    contains = _ratio(
        sum(1 for row in contains_rows if row.get("answer_contains_hit") is True),
        len(contains_rows),
    )
    judge_correct = (
        _ratio(sum(1 for row in judged if row.get("judge") == "correct"), len(judged))
        if judged
        else None
    )
    errors = _ratio(sum(1 for row in rows if row.get("reason") == "llm_error"), len(rows))
    return {
        "metrics": {
            "abstain_recall": round(abstain, 4),
            "false_refusal": round(false_refusal, 4),
            "citation_rate": round(citation_rate, 4),
            "cited_doc_hit": round(cited_doc, 4),
            "answer_contains_rate": round(contains, 4),
            "judge_correct_rate": round(judge_correct, 4) if judge_correct is not None else None,
            "judge_judged": len(judged),
            "llm_error_rate": round(errors, 4),
            "latency_p50_s": percentile(latencies, 0.50),
            "latency_p95_s": percentile(latencies, 0.95),
            "latency_mean_s": round(statistics.mean(latencies), 2) if latencies else 0.0,
        },
        "by_category": _by_category(negatives),
        "reasons": dict(Counter(str(row.get("reason")) for row in rows if row.get("refused"))),
    }
