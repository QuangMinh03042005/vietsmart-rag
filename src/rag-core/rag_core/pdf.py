"""Đọc PDF text layer hoặc OCR trang scan thành markdown từng trang.

Chi tiết: docs/rag-core/pdf.md và docs/rag-core/ocr.md
"""

import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pymupdf
import pymupdf4llm

from rag_core.config import Settings, get_settings
from rag_core.errors import DocumentError
from rag_core.ocr.base import OcrEngine, lines_to_markdown, mean_confidence
from rag_core.ocr.factory import get_engine
from rag_core.text import normalize_text

logger = logging.getLogger(__name__)

MIN_TEXT_CHARS = 200
_MARKDOWN_OPTIONS: dict[str, Any] = {
    "page_chunks": True,
    "use_ocr": False,
    "header": False,
    "footer": False,
    "show_progress": False,
}


class PdfTextError(DocumentError):
    """PDF không đọc được, không có text layer hoặc thiếu OCR."""


@dataclass(frozen=True, slots=True)
class PageText:
    page_no: int  # 1-based
    markdown: str
    source: str = "text"  # text | ocr
    confidence: float = 1.0
    ocr_engine: str = ""


def _validate(path: Path) -> None:
    if not path.is_file():
        raise PdfTextError(f"Không tìm thấy file PDF: {path}")
    if path.suffix.lower() != ".pdf":
        raise PdfTextError(f"Chỉ hỗ trợ PDF, nhận được: {path.name}")


def _page_index(page: pymupdf.Page) -> int:
    """Chỉ số 0-based; pymupdf type là int | None nên phải chuẩn hoá."""
    return int(page.number or 0)


def _render(page: pymupdf.Page, dpi: int) -> tuple[np.ndarray, pymupdf.Pixmap]:
    pix = page.get_pixmap(dpi=dpi)
    raw = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    rgb = raw[:, :, :3].copy() if pix.n >= 3 else np.repeat(raw[:, :, :1], 3, axis=2)
    return rgb, pix


def _text_markdowns(path: Path) -> dict[int, str]:
    raw = pymupdf4llm.to_markdown(str(path), **_MARKDOWN_OPTIONS)
    pages = cast(list[dict[str, Any]], raw)
    return {
        int(page["metadata"]["page_number"]): normalize_text(str(page["text"])) for page in pages
    }


def _ocr_page(
    engine: OcrEngine,
    page: pymupdf.Page,
    dpi: int,
    image_dir: Path | None,
) -> PageText:
    image, pix = _render(page, dpi)
    if image_dir is not None:
        image_dir.mkdir(parents=True, exist_ok=True)
        pix.save(str(image_dir / f"p{_page_index(page) + 1:04d}.png"))
    started = time.perf_counter()
    lines = engine.read_page(image)
    confidence = mean_confidence(lines)
    logger.info(
        "ocr page=%d dpi=%d lines=%d conf=%.3f %.1fs",
        _page_index(page) + 1,
        dpi,
        len(lines),
        confidence,
        time.perf_counter() - started,
    )
    return PageText(
        page_no=_page_index(page) + 1,
        markdown=normalize_text(lines_to_markdown(lines)),
        source="ocr",
        confidence=confidence,
        ocr_engine=engine.name,
    )


def read_pdf_pages(
    path: Path,
    *,
    ocr: bool = False,
    force_ocr: bool = False,
    settings: Settings | None = None,
) -> list[PageText]:
    """Trả markdown từng trang, OCR trang thiếu text layer khi được bật."""
    _validate(path)
    settings = settings or get_settings()
    try:
        document = pymupdf.open(path)
    except Exception as exc:  # pymupdf ném nhiều loại lỗi
        raise PdfTextError(f"Không mở được {path.name}: {exc}") from exc

    try:
        if document.page_count == 0:
            raise PdfTextError(f"{path.name} không có trang nào")
        scanned = [
            _page_index(page)
            for page in document
            if force_ocr or len(str(page.get_text("text")).strip()) < settings.ocr_min_page_chars
        ]
        if scanned and not ocr:
            pages_text = ", ".join(str(number + 1) for number in scanned[:5])
            raise PdfTextError(
                f"{path.name}: {len(scanned)} trang không có text layer (trang {pages_text}...). "
                "Bật OCR: RAGCORE_OCR_ENGINE=surya và uv sync --extra ocr"
            )
        if len(scanned) > settings.ocr_max_pages:
            raise PdfTextError(
                f"{path.name}: cần OCR {len(scanned)} trang, vượt giới hạn "
                f"{settings.ocr_max_pages} (RAGCORE_OCR_MAX_PAGES)"
            )

        engine = get_engine(settings) if scanned else None
        if force_ocr and engine is None:
            raise PdfTextError("force_ocr cần engine OCR; đặt RAGCORE_OCR_ENGINE=surya")

        markdowns = _text_markdowns(path) if len(scanned) < document.page_count else {}
        image_dir = (
            settings.pages_dir / hashlib.sha256(path.read_bytes()).hexdigest()
            if settings.keep_page_images and engine is not None
            else None
        )
        pages: list[PageText] = []
        for page in document:
            index = _page_index(page)
            page_no = index + 1
            if index not in scanned:
                pages.append(PageText(page_no=page_no, markdown=markdowns.get(page_no, "")))
                continue
            assert engine is not None  # đã kiểm tra ở trên
            pages.append(_ocr_page(engine, page, settings.ocr_dpi, image_dir))

        total_chars = sum(len(page.markdown) for page in pages)
        if total_chars < MIN_TEXT_CHARS:
            raise PdfTextError(
                f"{path.name} không có text layer (chỉ {total_chars} ký tự); "
                "cần OCR, v1 chưa hỗ trợ"
            )
        logger.debug(
            "Đọc %s: %d trang (%d OCR), %d ký tự",
            path.name,
            len(pages),
            len(scanned),
            total_chars,
        )
        return pages
    finally:
        document.close()


def write_markdown(pages: list[PageText], target: Path) -> Path:
    """Ghi markdown đã parse ra file để debug hoặc re-chunk không cần parse lại."""
    target.parent.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(f"<!-- page {page.page_no} -->\n{page.markdown}" for page in pages)
    target.write_text(body + "\n", encoding="utf-8")
    return target
