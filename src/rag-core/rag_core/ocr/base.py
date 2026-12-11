"""Hợp đồng OCR: engine trả block/paragraph đã có toạ độ + độ tin cậy.

Chi tiết: docs/rag-core/ocr.md
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class OcrLine:
    """Một block/paragraph OCR; text đã có xuống dòng nội bộ."""

    text: str
    bbox: tuple[float, float, float, float]
    confidence: float


class OcrEngine(Protocol):
    name: str

    def read_page(self, image: np.ndarray) -> list[OcrLine]: ...


def lines_to_markdown(lines: list[OcrLine]) -> str:
    """Ghép block thành markdown: mỗi block một đoạn, giữ thứ tự đọc."""
    return "\n\n".join(line.text.strip() for line in lines if line.text.strip())


def mean_confidence(lines: list[OcrLine]) -> float:
    scores = [line.confidence for line in lines if line.text.strip()]
    return sum(scores) / len(scores) if scores else 0.0
