"""Engine Surya 2.5 qua llama.cpp (GGUF).

Surya 0.24 quản lý process theo POSIX nên trên Windows cần shim nhỏ; nếu
RAGCORE_LLAMA_SERVER được set, ta trỏ thẳng binary llama-server cho Surya.
Chi tiết: docs/rag-core/ocr.md
"""

import html as html_lib
import importlib
import logging
import os
import re
import sys
from typing import Any

import numpy as np

from rag_core.config import Settings
from rag_core.ocr.base import OcrLine

logger = logging.getLogger(__name__)


def _patch_posix_spawn() -> None:
    """Surya spawn dùng os.waitpid(os.WNOHANG) — không có trên Windows."""
    if sys.platform != "win32":
        return
    if not hasattr(os, "WNOHANG"):
        os.WNOHANG = 1  # type: ignore[attr-defined]
        import psutil

        def fake_waitpid(pid: int, _options: int) -> tuple[int, int]:
            return (0, 0) if psutil.pid_exists(pid) else (pid, 0)

        os.waitpid = fake_waitpid  # type: ignore[attr-defined]
    if not hasattr(os, "killpg"):

        def fake_killpg(pid: int, sig: int) -> None:
            os.kill(pid, sig)

        os.killpg = fake_killpg  # type: ignore[attr-defined]


def _html_to_text(markup: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", markup)
    text = re.sub(r"</(p|div|h[1-6]|li|tr|td|th)>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


class SuryaEngine:
    name = "surya"

    def __init__(self, settings: Settings) -> None:
        _patch_posix_spawn()
        os.environ["SURYA_INFERENCE_BACKEND"] = "llamacpp"
        os.environ["IMAGE_DPI_HIGHRES"] = str(settings.ocr_dpi)
        if settings.llama_server:
            os.environ["LLAMA_CPP_BINARY"] = settings.llama_server
        # surya/PIL chỉ có trong extra "ocr" -> import động để base không cần cài
        recognition = importlib.import_module("surya.recognition")
        self._image_module: Any = importlib.import_module("PIL.Image")
        self._predictor: Any = recognition.RecognitionPredictor()
        self._dpi = settings.ocr_dpi

    def read_page(self, image: np.ndarray) -> list[OcrLine]:
        pil = self._image_module.fromarray(image)
        results = self._predictor([pil])
        blocks = [
            block
            for block in results[0].blocks
            if not getattr(block, "skipped", False) and getattr(block, "html", None)
        ]
        blocks.sort(key=lambda block: block.reading_order if block.reading_order is not None else 0)
        lines: list[OcrLine] = []
        for block in blocks:
            text = _html_to_text(block.html)
            if not text:
                continue
            xs = [point[0] for point in block.polygon]
            ys = [point[1] for point in block.polygon]
            lines.append(
                OcrLine(
                    text=text,
                    bbox=(min(xs), min(ys), max(xs), max(ys)),
                    confidence=float(block.confidence or 0.0),
                )
            )
        chars = sum(len(line.text) for line in lines)
        logger.debug("Surya: %d block, %d ký tự", len(lines), chars)
        return lines
