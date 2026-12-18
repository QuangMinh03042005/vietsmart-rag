"""Đọc TXT: một PageText."""

from pathlib import Path

from rag_core.errors import DocumentError
from rag_core.readers.base import PageText
from rag_core.text import normalize_text


def read_txt_pages(path: Path) -> list[PageText]:
    if not path.is_file():
        raise DocumentError(f"Không tìm thấy file TXT: {path}")
    text = normalize_text(path.read_text(encoding="utf-8", errors="replace"))
    if len(text) < 20:
        raise DocumentError(f"{path.name} không có nội dung")
    return [PageText(page_no=1, markdown=text, source="txt")]
