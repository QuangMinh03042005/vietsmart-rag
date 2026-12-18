"""Quét ngưỡng weak_match (+ rerank nếu bật) để cân bằng abstain và trả lời nhầm.
Chạy:
    uv run python scripts/tune_abstain.py --split dev
Đọc corpus trong DB + gold, in bảng trade-off, ghi JSON và biểu đồ.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rag_core.cli.commands import load_corpus
from rag_core.config import get_settings
from rag_core.eval.retrieval import EvalReport, QuestionResult, evaluate, load_questions
from rag_core.search.embedder import get_embedder
from rag_core.search.index import ChunkIndex
from rag_core.search.reranker import get_reranker

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = ROOT / "eval" / "gold_v3.json"
DEFAULT_OUT = ROOT / "docs" / "rag-core" / "figures" / "abstain_curve.png"
DEFAULT_JSON = ROOT / "data" / "rag-core" / "abstain_tuning.json"
MAX_FALSE_ABSTAIN = 0.05


def _flagged(
    result: QuestionResult,
    threshold: float,
    margin: float,
    rerank_threshold: float | None = None,
) -> bool:
    if result.top_dense < threshold:
        return True
    if margin > 0 and result.margin < margin:
        return True
    return (
        rerank_threshold is not None
        and result.top_rerank is not None
        and result.top_rerank < rerank_threshold
    )


def _score(
    report: EvalReport,
    threshold: float,
    margin: float,
    *,
    rerank_threshold: float | None = None,
) -> dict[str, float]:
    positives = [item for item in report.results if item.question.answerable]
    negatives = [item for item in report.results if not item.question.answerable]
    blocked_neg = sum(
        1 for item in negatives if _flagged(item, threshold, margin, rerank_threshold)
    )
    blocked_pos = sum(
        1 for item in positives if _flagged(item, threshold, margin, rerank_threshold)
    )
    recall = blocked_neg / len(negatives) if negatives else 0.0
    false_rate = blocked_pos / len(positives) if positives else 0.0
    precision = blocked_neg / (blocked_neg + blocked_pos) if blocked_neg + blocked_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    row: dict[str, float] = {
        "threshold": round(threshold, 3),
        "margin": round(margin, 3),
        "abstain_recall": round(recall, 4),
        "false_abstain": round(false_rate, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
    }
    if rerank_threshold is not None:
        row["rerank_threshold"] = round(rerank_threshold, 4)
    return row


def _sweep(report: EvalReport) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for step in range(40, 81):
        threshold = step / 100
        rows.append(_score(report, threshold, 0.0))
        for margin_step in range(1, 21):
            rows.append(_score(report, threshold, margin_step / 100))
    return rows


def _sweep_rerank(report: EvalReport, threshold: float, margin: float) -> list[dict[str, float]]:
    values = sorted({item.top_rerank for item in report.results if item.top_rerank is not None})
    return [
        _score(report, threshold, margin, rerank_threshold=value)
        for value in values
        if value is not None
    ]


def _pick(rows: list[dict[str, float]], *, constrained: bool) -> dict[str, float]:
    pool = (
        [row for row in rows if row["false_abstain"] <= MAX_FALSE_ABSTAIN] if constrained else rows
    )
    if not pool:
        return {}
    return max(pool, key=lambda row: (row["f1"], row["abstain_recall"], -row["false_abstain"]))


def _plot(rows: list[dict[str, float]], chosen: dict[str, float], out: Path) -> None:
    dense_only = [row for row in rows if row["margin"] == 0]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        [row["threshold"] for row in dense_only],
        [row["abstain_recall"] for row in dense_only],
        label="abstain recall",
    )
    ax.plot(
        [row["threshold"] for row in dense_only],
        [row["false_abstain"] for row in dense_only],
        label="false abstain",
    )
    ax.plot(
        [row["threshold"] for row in dense_only],
        [row["f1"] for row in dense_only],
        label="F1",
        linestyle="--",
    )
    if chosen:
        ax.axvline(chosen["threshold"], color="black", linestyle=":", label="chọn")
    ax.set_xlabel("Ngưỡng top_dense")
    ax.set_ylabel("Tỉ lệ")
    ax.set_ylim(0, 1.02)
    ax.set_title("Quét ngưỡng weak_match")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _review_negatives(report: EvalReport) -> None:
    print("\nCâu âm có top_dense cao (dễ bị coi là trả lời được):")
    for item in report.results:
        if item.question.answerable or item.top_dense < 0.5:
            continue
        snippet = " ".join(item.top_doc.split())[:70]
        print(f"  {item.question.id} dense={item.top_dense:.3f} | {item.question.question}")
        print(f"      top: {snippet}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Quét ngưỡng abstain.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--split", default="all", choices=("all", "dev", "test"))
    args = parser.parse_args()
    settings = get_settings()
    chunks, vectors = load_corpus()
    questions = [
        question
        for question in load_questions(args.gold)
        if args.split == "all" or question.split == args.split
    ]
    reranker = get_reranker()
    print(f"reranker: {settings.rerank_model or 'off'}")
    report = evaluate(
        ChunkIndex(chunks, vectors),
        get_embedder(),
        questions,
        top_k=args.top_k,
        reranker=reranker,
    )
    rows = _sweep(report)
    best = _pick(rows, constrained=False)
    chosen = _pick(rows, constrained=True)
    print(f"| {'t':>5} | {'margin':>6} | abstain | false | precision | F1 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for threshold in (0.50, 0.55, 0.60, 0.65, 0.70):
        row = _score(report, threshold, 0.0)
        print(
            f"| {row['threshold']:>5} | {row['margin']:>6} | {row['abstain_recall']:.3f} | "
            f"{row['false_abstain']:.3f} | {row['precision']:.3f} | {row['f1']:.3f} |"
        )
    print(f"\nTốt nhất theo F1: {best}")
    print(f"Tốt nhất với false_abstain <= {MAX_FALSE_ABSTAIN:.0%}: {chosen}")
    chosen_rerank: dict[str, float] = {}
    rerank_rows: list[dict[str, float]] = []
    if any(item.top_rerank is not None for item in report.results):
        base = chosen or best or {"threshold": 0.5, "margin": 0.0}
        rerank_rows = _sweep_rerank(report, base["threshold"], base["margin"])
        chosen_rerank = _pick(rerank_rows, constrained=True)
        print(f"Reranker tốt nhất: {chosen_rerank}")
    _review_negatives(report)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(
            {
                "split": args.split,
                "reranker": settings.rerank_model or None,
                "best_f1": best,
                "chosen": chosen,
                "rerank_chosen": chosen_rerank,
                "rows": rows,
                "rerank_rows": rerank_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _plot(rows, chosen, args.out)
    print(f"\nJSON: {args.json}\nẢnh: {args.out}")


if __name__ == "__main__":
    main()
