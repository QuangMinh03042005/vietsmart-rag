"""Đo abstain end-to-end: ngưỡng dense + LLM tự từ chối.

Chạy (cần Ollama):
    uv run python scripts/eval_answer.py --gold src/rag-core/eval/gold_v2.json

In tỉ lệ từ chối đúng trên câu ngoài phạm vi và tỉ lệ từ chối nhầm trên câu trả lời được.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from rag_core.commands import load_corpus
from rag_core.eval import load_questions
from rag_core.index import ChunkIndex
from rag_core.rag import answer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = ROOT / "src" / "rag-core" / "eval" / "gold_v2.json"
DEFAULT_OUT = ROOT / "data" / "rag-core" / "answer_eval.json"


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    """Ghi tạm sau mỗi câu để gián đoạn không mất kết quả."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Đo abstain end-to-end.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="chỉ chạy N câu đầu (0 = tất cả)")
    args = parser.parse_args()

    chunks, vectors = load_corpus()
    index = ChunkIndex(chunks, vectors)
    questions = load_questions(args.gold)
    if args.limit:
        questions = questions[: args.limit]

    rows: list[dict[str, object]] = []
    if args.out.exists():
        # chạy lại sau khi gián đoạn: giữ kết quả đã có, chỉ chạy câu còn thiếu
        previous = json.loads(args.out.read_text(encoding="utf-8"))
        rows = list(previous.get("rows", []))
        print(f"Tiếp tục: đã có {len(rows)} câu", flush=True)
    done = {str(row["id"]) for row in rows}
    for number, question in enumerate(questions, start=1):
        if question.id in done:
            continue
        result = answer(question.question, chunks, vectors, top_k=args.top_k, index=index)
        rows.append(
            {
                "id": question.id,
                "split": question.split,
                "category": question.category,
                "answerable": question.answerable,
                "refused": result.refused,
                "reason": result.reason,
                "citations": len(result.citations),
                "answer_chars": len(result.text),
            }
        )
        mark = "TỪ CHỐI" if result.refused else "trả lời"
        print(f"[{number}/{len(questions)}] {question.id} {mark} ({result.reason})", flush=True)
        _write(args.out, rows)

    positives = [row for row in rows if row["answerable"]]
    negatives = [row for row in rows if not row["answerable"]]
    abstain = sum(1 for row in negatives if row["refused"]) / len(negatives) if negatives else 0.0
    false_refusal = (
        sum(1 for row in positives if row["refused"]) / len(positives) if positives else 0.0
    )
    answered = [row for row in positives if not row["refused"]]
    cited = sum(1 for row in answered if row["citations"]) / len(answered) if answered else 0.0

    by_category: dict[str, list[int]] = {}
    for row in negatives:
        key = str(row["category"] or "khac")
        bucket = by_category.setdefault(key, [0, 0])
        bucket[0] += int(bool(row["refused"]))
        bucket[1] += 1

    print("\n| nhóm | bị chặn | tổng | tỉ lệ |")
    print("| --- | --- | --- | --- |")
    for key, (blocked, total) in sorted(by_category.items()):
        print(f"| {key} | {blocked} | {total} | {blocked / total:.2f} |")
    print(
        f"\nabstain_recall={abstain:.3f} false_refusal={false_refusal:.3f} "
        f"citation_rate={cited:.3f}"
    )
    print(f"lý do: {dict(Counter(str(row['reason']) for row in rows if row['refused']))}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "metrics": {
                    "abstain_recall": round(abstain, 4),
                    "false_refusal": round(false_refusal, 4),
                    "citation_rate": round(cited, 4),
                },
                "by_category": dict(by_category.items()),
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
