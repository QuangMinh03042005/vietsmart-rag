"""Đọc CSV thành markdown table, mỗi 300 dòng một "trang"."""

import csv
import logging
from pathlib import Path

from rag_core.errors import DocumentError
from rag_core.readers.base import PageText
from rag_core.text import normalize_text

logger = logging.getLogger(__name__)
ROWS_PER_PAGE = 300


def _table(header: list[str], rows: list[list[str]]) -> str:
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"

    lines = [line(header), "|" + "---|" * len(header)]
    lines.extend(line(row) for row in rows)
    return "\n".join(lines)


def read_csv_pages(path: Path) -> list[PageText]:
    if not path.is_file():
        raise DocumentError(f"Không tìm thấy file CSV: {path}")
    try:
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            rows = [[cell.strip() for cell in row] for row in csv.reader(handle)]
    except OSError as exc:
        raise DocumentError(f"Không đọc được {path.name}: {exc}") from exc
    rows = [row for row in rows if any(row)]
    if not rows:
        raise DocumentError(f"{path.name} không có dữ liệu")

    header, data = rows[0], rows[1:]
    width = len(header)
    pages: list[PageText] = []
    for start in range(0, max(len(data), 1), ROWS_PER_PAGE):
        block = [row + [""] * (width - len(row)) for row in data[start : start + ROWS_PER_PAGE]]
        markdown = normalize_text(_table(header, block))
        pages.append(PageText(page_no=len(pages) + 1, markdown=markdown, source="csv"))
    logger.info("csv pages=%d rows=%d", len(pages), len(data))
    return pages
