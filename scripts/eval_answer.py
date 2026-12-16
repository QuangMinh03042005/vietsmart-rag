"""Đo chất lượng trả lời end-to-end: abstain, citation, nội dung và độ trễ.
Chạy (cần Ollama):
    uv run python scripts/eval_answer.py --gold src/rag-core/eval/gold_v2.json --judge
In JSON gồm từng câu (xem lại được bằng --resume) và metric tổng hợp.
"""

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from rag_core import llm
from rag_core.commands import load_corpus
from rag_core.eval import Question, is_relevant, load_questions
from rag_core.index import ChunkIndex
from rag_core.rag import Answer, answer, cited_indices

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = ROOT / "src" / "rag-core" / "eval" / "gold_v3.json"
DEFAULT_OUT = ROOT / "data" / "rag-core" / "answer_eval.json"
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


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    """Ghi tạm sau mỗi câu để gián đoạn không mất kết quả."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _load_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    rows = data.get("rows", []) if isinstance(data, dict) else []
    complete = [row for row in rows if set(row) >= REQUIRED_ROW_KEYS]
    if len(complete) != len(rows):
        print(f"Bỏ {len(rows) - len(complete)} dòng cũ thiếu trường", flush=True)
    return complete


def _normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def _parse_verdict(reply: str) -> tuple[str, str]:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and str(data.get("verdict", "")).lower() in _VERDICTS:
            return str(data["verdict"]).lower(), str(data.get("reason", ""))[:200]
    return "unparsed", reply[:200]


def _judge(question: str, expected: str, reply_text: str) -> tuple[str, str]:
    prompt = JUDGE_PROMPT.format(
        question=question,
        expected=expected,
        answer=reply_text,
    )
    try:
        reply = llm.chat([{"role": "user", "content": prompt}])
    except llm.LlmError as exc:
        return "error", str(exc)[:200]
    return _parse_verdict(reply)


def _answer_row(question: Question, result: Answer, latency: float) -> dict[str, object]:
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


def _needs_judge(question: Question, row: dict[str, object]) -> bool:
    return (
        question.answerable
        and not bool(row.get("refused"))
        and bool(row.get("answer_contains"))
        and row.get("judge") not in _VERDICTS
    )


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(q * (len(ordered) - 1))))
    return round(ordered[index], 3)


def _summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    positives = [row for row in rows if bool(row.get("answerable"))]
    negatives = [row for row in rows if not bool(row.get("answerable"))]
    answered = [row for row in positives if not bool(row.get("refused"))]
    abstain = (
        sum(1 for row in negatives if bool(row.get("refused"))) / len(negatives)
        if negatives
        else 0.0
    )
    false_refusal = (
        sum(1 for row in positives if bool(row.get("refused"))) / len(positives)
        if positives
        else 0.0
    )
    cited = (
        sum(1 for row in answered if bool(row.get("citations"))) / len(answered)
        if answered
        else 0.0
    )
    cited_doc = (
        sum(1 for row in answered if row.get("cited_doc_hit") is True) / len(answered)
        if answered
        else 0.0
    )
    contains_rows = [row for row in positives if row.get("answer_contains")]
    contains = (
        sum(1 for row in contains_rows if row.get("answer_contains_hit") is True)
        / len(contains_rows)
        if contains_rows
        else 0.0
    )
    judged = [row for row in positives if row.get("judge") in _VERDICTS]
    judge_correct = (
        sum(1 for row in judged if row.get("judge") == "correct") / len(judged) if judged else None
    )
    errors = sum(1 for row in rows if row.get("reason") == "llm_error") / len(rows) if rows else 0.0
    latencies = [
        float(row["latency_s"]) for row in rows if isinstance(row.get("latency_s"), (int, float))
    ]
    by_category: dict[str, list[int]] = {}
    for row in negatives:
        key = str(row.get("category") or "khac")
        bucket = by_category.setdefault(key, [0, 0])
        bucket[0] += int(bool(row.get("refused")))
        bucket[1] += 1
    return {
        "metrics": {
            "abstain_recall": round(abstain, 4),
            "false_refusal": round(false_refusal, 4),
            "citation_rate": round(cited, 4),
            "cited_doc_hit": round(cited_doc, 4),
            "answer_contains_rate": round(contains, 4),
            "judge_correct_rate": round(judge_correct, 4) if judge_correct is not None else None,
            "judge_judged": len(judged),
            "llm_error_rate": round(errors, 4),
            "latency_p50_s": _percentile(latencies, 0.50),
            "latency_p95_s": _percentile(latencies, 0.95),
            "latency_mean_s": round(statistics.mean(latencies), 2) if latencies else 0.0,
        },
        "by_category": {key: tuple(value) for key, value in sorted(by_category.items())},
        "reasons": dict(Counter(str(row.get("reason")) for row in rows if row.get("refused"))),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Đo chất lượng trả lời end-to-end.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--split", default="all", choices=("all", "dev", "test"))
    parser.add_argument("--limit", type=int, default=0, help="chỉ chạy N câu đầu (0 = tất cả)")
    parser.add_argument("--judge", action="store_true", help="chấm thêm bằng LLM judge local")
    args = parser.parse_args()
    chunks, vectors = load_corpus()
    index = ChunkIndex(chunks, vectors)
    questions = [
        question
        for question in load_questions(args.gold)
        if args.split == "all" or question.split == args.split
    ]
    if args.limit:
        questions = questions[: args.limit]
    rows = _load_rows(args.out)
    by_id = {str(row["id"]): row for row in rows}
    for number, question in enumerate(questions, start=1):
        row = by_id.get(question.id)
        if row is None:
            started = time.perf_counter()
            result = answer(question.question, chunks, vectors, top_k=args.top_k, index=index)
            elapsed = time.perf_counter() - started
            row = _answer_row(question, result, elapsed)
            rows.append(row)
            by_id[question.id] = row
            mark = "TỪ CHỐI" if result.refused else "trả lời"
            print(f"[{number}/{len(questions)}] {question.id} {mark} {elapsed:.1f}s", flush=True)
            _write(args.out, rows)
        elif number <= 20 or number % 20 == 0:
            print(f"[{number}/{len(questions)}] {question.id} dùng kết quả cũ", flush=True)
        if args.judge and _needs_judge(question, row):
            verdict, reason = _judge(
                question.question,
                str(row.get("answer_contains") or ""),
                str(row.get("answer") or ""),
            )
            row["judge"] = verdict
            row["judge_reason"] = reason
            print(f"    judge {question.id}: {verdict}", flush=True)
            _write(args.out, rows)
    summary = _summarize(rows)
    metrics = summary["metrics"]
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"lý do từ chối: {summary['reasons']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "metrics": metrics,
                "by_category": summary["by_category"],
                "reasons": summary["reasons"],
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"JSON: {args.out}")


if __name__ == "__main__":
    main()
