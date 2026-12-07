"""Đọc PDF text layer bằng pymupdf4llm, mỗi trang một khối markdown.

Chi tiết lý do chọn tham số: docs/rag-core/pdf.md
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pymupdf4llm

from rag_core.text import normalize_text

logger = logging.getLogger(__name__)

MIN_TEXT_CHARS = 200
_MARKDOWN_OPTIONS: dict[str, Any] = {
    "page_chunks": True,
    "use_ocr": False,  # v1 chỉ nhận PDF có text layer
    "header": False,  # bỏ header/footer lặp lại giữa các trang
    "footer": False,
    "show_progress": False,
}


class PdfTextError(ValueError):
    """PDF không đọc được hoặc không có text layer."""


@dataclass(frozen=True, slots=True)
class PageText:
    page_no: int  # 1-based
    markdown: str


def read_pdf_pages(path: Path) -> list[PageText]:
    """Parse PDF thành markdown từng trang, kèm số trang để trích dẫn."""
    if not path.is_file():
        raise PdfTextError(f"Không tìm thấy file PDF: {path}")
    if path.suffix.lower() != ".pdf":
        raise PdfTextError(f"Chỉ hỗ trợ PDF, nhận được: {path.name}")
    try:
        raw = pymupdf4llm.to_markdown(str(path), **_MARKDOWN_OPTIONS)
    except Exception as exc:  # pymupdf ném nhiều loại lỗi khác nhau
        raise PdfTextError(f"Không parse được {path.name}: {exc}") from exc

    # pymupdf4llm trả list[dict] không có kiểu -> cast ở biên I/O
    pages = cast(list[dict[str, Any]], raw)
    result = [
        PageText(
            page_no=int(page["metadata"]["page_number"]),
            markdown=normalize_text(page["text"]),
        )
        for page in pages
    ]
    total_chars = sum(len(page.markdown) for page in result)
    if total_chars < MIN_TEXT_CHARS:
        raise PdfTextError(
            f"{path.name} không có text layer (chỉ {total_chars} ký tự); cần OCR, v1 chưa hỗ trợ"
        )
    logger.debug("Đọc %s: %d trang, %d ký tự", path.name, len(result), total_chars)
    return result


def write_markdown(pages: list[PageText], target: Path) -> Path:
    """Ghi markdown đã parse ra file để debug hoặc re-chunk không cần parse lại."""
    target.parent.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(f"<!-- page {page.page_no} -->\n{page.markdown}" for page in pages)
    target.write_text(body + "\n", encoding="utf-8")
    return target
