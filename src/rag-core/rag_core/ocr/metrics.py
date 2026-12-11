"""Metric OCR: CER/WER trên chuỗi đã chuẩn hoá.

Chi tiết: docs/rag-core/ocr.md
"""

import re
from collections.abc import Sequence

from rag_core.text import normalize_text


def normalize_for_ocr(text: str) -> str:
    """Gộp khoảng trắng để so sánh OCR với text layer."""
    return re.sub(r"\s+", " ", normalize_text(text)).strip()


def edit_distance(reference: Sequence[object], hypothesis: Sequence[object]) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ref_item != hyp_item),
                )
            )
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize_for_ocr(reference), normalize_for_ocr(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    ref = normalize_for_ocr(reference).split()
    hyp = normalize_for_ocr(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)
