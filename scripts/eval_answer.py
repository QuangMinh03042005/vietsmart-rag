"""Đo chất lượng trả lời end-to-end: abstain, citation, nội dung, độ trễ và judge mẫu.
Chạy (cần Ollama):
    uv run python scripts/eval_answer.py --gold <gold.json> --judge --judge-limit 40
In JSON gồm từng câu (resume theo id), metric tổng hợp và cấu hình lần chạy.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import httpx
import numpy as np

from rag_core.answer import llm
from rag_core.answer.rag import Answer, answer
from rag_core.chunking.chunker import Chunk
from rag_core.cli.commands import load_corpus
from rag_core.config import get_settings
from rag_core.eval.answer_eval import (
    answer_row,
    judge,
    judge_candidates,
    load_rows,
    summarize,
    write_rows,
)
from rag_core.eval.retrieval import Question, load_questions
from rag_core.search.index import ChunkIndex

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = ROOT / "eval" / "gold_v3.json"
DEFAULT_OUT = ROOT / "data" / "rag-core" / "answer_eval.json"


def _answer_one(
    question: Question,
    chunks: list[Chunk],
    vectors: np.ndarray,
    index: ChunkIndex,
    top_k: int,
    chat_fn: Callable[[list[dict[str, str]]], str],
) -> tuple[Question, Answer, float]:
    started = time.perf_counter()
    result = answer(
        question.question,
        chunks,
        vectors,
        top_k=top_k,
        index=index,
        chat_fn=chat_fn,
    )
    return question, result, time.perf_counter() - started


def _progress(number: int, total: int, question: Question, result: Answer, elapsed: float) -> None:
    mark = "TỪ CHỐI" if result.refused else "trả lời"
    print(f"[{number}/{total}] {question.id} {mark} {elapsed:.1f}s", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Đo chất lượng trả lời end-to-end.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--split", default="all", choices=("all", "dev", "test"))
    parser.add_argument("--limit", type=int, default=0, help="chỉ chạy N câu đầu (0 = tất cả)")
    parser.add_argument("--workers", type=int, default=1, help="số câu trả lời song song (>=1)")
    parser.add_argument("--judge", action="store_true", help="chấm thêm bằng LLM judge local")
    parser.add_argument(
        "--judge-limit",
        type=int,
        default=0,
        help="chỉ judge mẫu N câu dương deterministic (0 = tất cả)",
    )
    args = parser.parse_args()
    settings = get_settings()
    workers = max(1, args.workers)
    chunks, vectors = load_corpus()
    index = ChunkIndex(chunks, vectors)
    questions = [
        question
        for question in load_questions(args.gold)
        if args.split == "all" or question.split == args.split
    ]
    if args.limit:
        questions = questions[: args.limit]
    rows = load_rows(args.out)
    by_id = {str(row["id"]): row for row in rows}
    pending = [(number, q) for number, q in enumerate(questions, 1) if q.id not in by_id]
    for number, question in enumerate(questions, 1):
        if question.id in by_id and (number <= 20 or number % 20 == 0):
            print(f"[{number}/{len(questions)}] {question.id} dùng kết quả cũ", flush=True)
    print(f"workers={workers}, còn {len(pending)} câu cần trả lời", flush=True)
    lock = Lock()
    with httpx.Client(timeout=settings.llm_timeout) as http_client:

        def chat_fn(messages: list[dict[str, str]]) -> str:
            return llm.chat(messages, client=http_client)

        if workers == 1:
            for number, question in pending:
                question, result, elapsed = _answer_one(
                    question, chunks, vectors, index, args.top_k, chat_fn
                )
                rows.append(answer_row(question, result, elapsed))
                by_id[question.id] = rows[-1]
                write_rows(args.out, rows)
                _progress(number, len(questions), question, result, elapsed)
        elif pending:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_answer_one, q, chunks, vectors, index, args.top_k, chat_fn): number
                    for number, q in pending
                }
                for future in as_completed(futures):
                    number = futures[future]
                    question, result, elapsed = future.result()
                    row = answer_row(question, result, elapsed)
                    with lock:
                        rows.append(row)
                        by_id[question.id] = row
                        write_rows(args.out, rows)
                    _progress(number, len(questions), question, result, elapsed)

        if args.judge:
            candidates = judge_candidates(questions, by_id, args.judge_limit)
            print(f"Judge {len(candidates)} câu", flush=True)
            if workers == 1:
                for question in candidates:
                    row = by_id[question.id]
                    verdict, reason = judge(
                        question.question,
                        str(row.get("answer_contains") or ""),
                        str(row.get("answer") or ""),
                        client=http_client,
                    )
                    row["judge"] = verdict
                    row["judge_reason"] = reason
                    write_rows(args.out, rows)
                    print(f"    judge {question.id}: {verdict}", flush=True)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {
                        pool.submit(
                            judge,
                            question.question,
                            str(by_id[question.id].get("answer_contains") or ""),
                            str(by_id[question.id].get("answer") or ""),
                            client=http_client,
                        ): question
                        for question in candidates
                    }
                    for future in as_completed(futures):
                        question = futures[future]
                        verdict, reason = future.result()
                        with lock:
                            row = by_id[question.id]
                            row["judge"] = verdict
                            row["judge_reason"] = reason
                            write_rows(args.out, rows)
                        print(f"    judge {question.id}: {verdict}", flush=True)

    summary = summarize(rows)
    metrics = summary["metrics"]
    run_info = {
        "workers": workers,
        "judge_limit": args.judge_limit,
        "llm_model": settings.llm_model,
        "llm_timeout": settings.llm_timeout,
        "llm_max_tokens": settings.llm_max_tokens,
    }
    print("\n" + json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"lý do từ chối: {summary['reasons']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "run": run_info,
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
