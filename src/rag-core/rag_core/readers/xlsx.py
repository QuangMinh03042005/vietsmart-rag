"""Đọc XLSX: mỗi sheet thành markdown table.

Chi tiết: docs/rag-core/formats.md
"""

import logging
from pathlib import Path

import openpyxl
from openpyxl.worksheet.worksheet import Worksheet

from rag_core.errors import DocumentError
from rag_core.readers.base import PageText
from rag_core.text import normalize_text

logger = logging.getLogger(__name__)


def _sheet_markdown(worksheet: Worksheet) -> str:
    rows: list[list[str]] = []
    for values in worksheet.iter_rows(values_only=True):
        cells = [
            ("" if value is None else str(value)).strip().replace("|", "\\|") for value in values
        ]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    normalized = [row + [""] * (width - len(row)) for row in rows]
    lines = [f"# {worksheet.title}", ""]
    lines.append("| " + " | ".join(normalized[0]) + " |")
    lines.append("|" + "---|" * width)
    lines.extend("| " + " | ".join(row) + " |" for row in normalized[1:])
    return "\n".join(lines)


def read_xlsx_pages(path: Path) -> list[PageText]:
    """Mỗi sheet là một PageText (page_no = thứ tự sheet)."""
    if not path.is_file():
        raise DocumentError(f"Không tìm thấy file XLSX: {path}")
    try:
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:
        raise DocumentError(f"Không đọc được {path.name}: {exc}") from exc

    pages: list[PageText] = []
    try:
        for index, worksheet in enumerate(workbook.worksheets, start=1):
            markdown = normalize_text(_sheet_markdown(worksheet))
            if markdown:
                pages.append(PageText(page_no=index, markdown=markdown, source="xlsx"))
    finally:
        workbook.close()
    if not pages:
        raise DocumentError(f"{path.name} không có dữ liệu")
    logger.info("xlsx sheets=%d", len(pages))
    return pages
