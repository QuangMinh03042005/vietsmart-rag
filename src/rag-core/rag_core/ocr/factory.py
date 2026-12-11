"""Chọn OCR engine theo cấu hình; báo lỗi rõ khi thiếu extra."""

from rag_core.config import Settings
from rag_core.ocr.base import OcrEngine


def get_engine(settings: Settings) -> OcrEngine | None:
    name = settings.ocr_engine.strip().lower()
    if name in {"", "none", "off"}:
        return None
    if name == "surya":
        try:
            from rag_core.ocr.surya_engine import SuryaEngine
        except ModuleNotFoundError as exc:
            raise RuntimeError("Thiếu dependency OCR. Chạy: uv sync --extra ocr") from exc
        return SuryaEngine(settings)
    raise ValueError(f"OCR engine không hỗ trợ: {settings.ocr_engine!r} (chọn none|surya)")
