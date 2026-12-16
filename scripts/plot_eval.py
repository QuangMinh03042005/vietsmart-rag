"""Vẽ biểu đồ eval retrieval từ corpus đã ingest + gold JSON.

Chạy:
    uv run python scripts/plot_eval.py --gold src/rag-core/eval/gold_v2.json
Ghi PNG vào docs/rag-core/figures/.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rag_core.commands import load_corpus
from rag_core.embedder import get_embedder
from rag_core.eval import EvalReport, evaluate, load_questions
from rag_core.index import ChunkIndex

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = ROOT / "src" / "rag-core" / "eval" / "gold_v3.json"
DEFAULT_OUT = ROOT / "docs" / "rag-core" / "figures"
OCR_REPORT = ROOT / "data" / "rag-core" / "ocr_eval.json"
ANSWER_REPORT = ROOT / "data" / "rag-core" / "answer_eval.json"

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": 0.3})


def _subset(report: EvalReport, split: str) -> EvalReport:
    results = tuple(
        result for result in report.results if split == "all" or result.question.split == split
    )
    if not results:
        raise SystemExit(f"Không có câu nào cho split={split}")
    return EvalReport(results, report.top_k, report.dense_weight, report.bm25_weight)


def _metrics(report: EvalReport) -> dict[str, float]:
    return {
        "Recall@1": report.recall_at(1),
        "Recall@5": report.recall_at(5),
        "Recall@10": report.recall_at(10),
        "MRR": report.mrr(),
        "citation_hit": report.citation_precision(),
        "abstain": report.abstain_rate(),
    }


def _bar_metrics(reports: dict[str, EvalReport], out: Path) -> None:
    names = list(_metrics(next(iter(reports.values()))))
    splits = list(reports)
    width = 0.8 / len(splits)
    fig, ax = plt.subplots(figsize=(11, 5))
    for index, split in enumerate(splits):
        values = list(_metrics(reports[split]).values())
        positions = [i + index * width for i in range(len(names))]
        bars = ax.bar(positions, values, width, label=split)
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f"{value:.2f}",
                ha="center",
                fontsize=8,
            )
    ax.set_xticks([i + width * (len(splits) - 1) / 2 for i in range(len(names))])
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Giá trị")
    ax.set_title("Retrieval eval — theo split")
    ax.legend(title="split")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _rank_hist(report: EvalReport, out: Path) -> None:
    ranks = Counter(
        result.rank if result.rank is not None else 0
        for result in report.results
        if result.question.answerable
    )
    labels = ["miss"] + [str(rank) for rank in range(1, 11)]
    values = [ranks.get(0, 0)] + [ranks.get(rank, 0) for rank in range(1, 11)]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(labels, values, color="#4c72b0")
    bars[0].set_color("#c44e52")
    for bar, value in zip(bars, values, strict=True):
        if value:
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.1, str(value), ha="center")
    ax.set_xlabel("Hạng của chunk đúng đầu tiên")
    ax.set_ylabel("Số câu")
    ax.set_title("Phân bố hạng (toàn bộ câu trả lời được)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _per_doc(report: EvalReport, out: Path) -> None:
    counts: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    for result in report.results:
        if not result.question.answerable:
            continue
        doc = result.question.expect_doc
        counts[doc] += 1
        if result.rank == 1:
            hits[doc] += 1
    rows = sorted(counts, key=lambda doc: (-hits[doc] / counts[doc], -counts[doc]))[:12]
    ratios = [hits[doc] / counts[doc] for doc in rows]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(list(reversed(rows)), list(reversed(ratios)), color="#55a868")
    for bar, ratio in zip(bars, reversed(ratios), strict=True):
        ax.text(ratio + 0.01, bar.get_y() + bar.get_height() / 2, f"{ratio:.0%}", va="center")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Tỉ lệ top-1 đúng")
    ax.set_title("Recall@1 theo tài liệu (12 tài liệu có nhiều câu nhất)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _ocr(ocr_report: Path, out: Path) -> None:
    if not ocr_report.exists():
        return
    payload = json.loads(ocr_report.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if not rows:
        return
    labels = [f"tr.{row['page']}" for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.35
    positions = range(len(rows))
    bars1 = ax.bar(
        [p - width / 2 for p in positions], [row["cer"] for row in rows], width, label="CER"
    )
    bars2 = ax.bar(
        [p + width / 2 for p in positions], [row["wer"] for row in rows], width, label="WER"
    )
    for bar in [*bars1, *bars2]:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{bar.get_height():.3f}",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Tỉ lệ lỗi")
    ax.set_title("OCR synthetic — CER/WER theo trang")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _answer_metrics(path: Path, out: Path) -> bool:
    if not path.exists():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    if not isinstance(metrics, dict) or "cited_doc_hit" not in metrics:
        return False
    keys = [
        "abstain_recall",
        "false_refusal",
        "citation_rate",
        "cited_doc_hit",
        "answer_contains_rate",
        "judge_correct_rate",
    ]
    names = [key for key in keys if metrics.get(key) is not None]
    values = [float(metrics[key]) for key in names]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(names, values, color="#4c72b0")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Tỉ lệ")
    ax.set_title("Answer eval end-to-end")
    ax.tick_params(axis="x", rotation=20)
    for index, value in enumerate(values):
        ax.text(index, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ eval.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    chunks, vectors = load_corpus()
    questions = load_questions(args.gold)
    index = ChunkIndex(chunks, vectors)
    report = evaluate(index, get_embedder(), questions, top_k=10)

    args.out.mkdir(parents=True, exist_ok=True)
    reports = {split: _subset(report, split) for split in ("all", "dev", "test")}
    _bar_metrics(reports, args.out / "eval_metrics.png")
    _rank_hist(report, args.out / "eval_rank.png")
    _per_doc(report, args.out / "eval_per_doc.png")
    _ocr(OCR_REPORT, args.out / "ocr_metrics.png")
    _answer_metrics(ANSWER_REPORT, args.out / "answer_metrics.png")

    print("| split | " + " | ".join(_metrics(reports["all"])) + " |")
    for split, sub in reports.items():
        values = " | ".join(f"{value:.3f}" for value in _metrics(sub).values())
        print(f"| {split} | {values} |")
    print(f"Ảnh: {args.out}")


if __name__ == "__main__":
    main()
