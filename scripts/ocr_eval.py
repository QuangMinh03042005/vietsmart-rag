"""Đo CER/WER của OCR trên các trang render từ PDF text layer.

Chạy (cần extra ocr + llama-server):
    uv run python scripts/ocr_eval.py --pages 8 --dpi 200
Ghi báo cáo: data/rag-core/ocr_eval.json
"""

import argparse
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pymupdf

from rag_core.config import get_settings
from rag_core.ocr.base import lines_to_markdown
from rag_core.ocr.factory import get_engine
from rag_core.ocr.metrics import cer, wer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF_DIR = ROOT / "data" / "raw" / "pdf"
DEFAULT_OUT = ROOT / "data" / "rag-core" / "ocr_eval.json"
MAX_PAGES_PER_DOC = 3


def _render(page: pymupdf.Page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi)
    raw = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return raw[:, :, :3].copy() if pix.n >= 3 else np.repeat(raw[:, :, :1], 3, axis=2)


def _plan(pdfs: list[Path], max_pages: int) -> list[tuple[Path, int]]:
    pages: list[tuple[Path, int]] = []
    for pdf in pdfs:
        with pymupdf.open(pdf) as document:
            count = min(document.page_count, MAX_PAGES_PER_DOC)
            pages.extend((pdf, number + 1) for number in range(count))
    return pages[:max_pages]


def main() -> None:
    parser = argparse.ArgumentParser(description="Đo CER/WER OCR trên PDF text layer.")
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--pages", type=int, default=6, help="số trang tối đa")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    settings = replace(get_settings(), ocr_dpi=args.dpi)
    engine = get_engine(settings)
    if engine is None:
        raise SystemExit("Chưa bật OCR: đặt RAGCORE_OCR_ENGINE=surya")

    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"Không tìm thấy PDF trong {args.pdf_dir}")

    rows: list[dict[str, object]] = []
    for pdf, page_no in _plan(pdfs, args.pages):
        with pymupdf.open(pdf) as document:
            page = document[page_no - 1]
            truth = str(page.get_text("text"))
            image = _render(page, args.dpi)
        started = time.perf_counter()
        text = lines_to_markdown(engine.read_page(image))
        elapsed = time.perf_counter() - started
        row = {
            "pdf": pdf.name,
            "page": page_no,
            "dpi": args.dpi,
            "seconds": round(elapsed, 1),
            "cer": round(cer(truth, text), 4),
            "wer": round(wer(truth, text), 4),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    summary = {
        "engine": engine.name,
        "dpi": args.dpi,
        "pages": len(rows),
        "mean_cer": round(statistics.mean(float(r["cer"]) for r in rows), 4),
        "mean_wer": round(statistics.mean(float(r["wer"]) for r in rows), 4),
        "mean_seconds": round(statistics.mean(float(r["seconds"]) for r in rows), 1),
        "note": "render từ text layer — synthetic, không đại diện scan mờ/nghiêng",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"Đã ghi: {args.out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
