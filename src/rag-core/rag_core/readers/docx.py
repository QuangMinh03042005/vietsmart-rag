"""Đọc DOCX thành markdown theo block; DOCX không có số trang thật.

Chi tiết: docs/rag-core/formats.md
"""

import logging
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from rag_core.errors import DocumentError
from rag_core.readers.base import PageText
from rag_core.text import normalize_text

logger = logging.getLogger(__name__)


def _paragraph_markdown(paragraph: Paragraph) -> str:
    text = paragraph.text.strip()
    if not text:
        return ""
    style = (paragraph.style.name if paragraph.style is not None else "") or ""
    if style.lower().startswith("heading"):
        level = style.split()[-1]
        depth = int(level) if level.isdigit() else 2
        return f"{'#' * min(depth, 6)} {text}"
    if style.lower() in {"title", "subtitle"}:
        return f"# {text}"
    return text


def _table_markdown(table: Table) -> str:
    rows: list[str] = []
    for row in table.rows:
        cells = [cell.text.strip().replace("|", "\\|") for cell in row.cells]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    if not rows:
        return ""
    columns = rows[0].count("|") - 1
    separator = "|" + "---|" * columns
    return "\n".join([rows[0], separator, *rows[1:]])


def read_docx_pages(path: Path) -> list[PageText]:
    """Một PageText cho cả tài liệu: DOCX không có khái niệm trang cố định."""
    if not path.is_file():
        raise DocumentError(f"Không tìm thấy file DOCX: {path}")
    try:
        document = Document(str(path))
    except Exception as exc:
        raise DocumentError(f"Không đọc được {path.name}: {exc}") from exc

    blocks: list[str] = []
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            text = _paragraph_markdown(Paragraph(child, document))
        elif child.tag == qn("w:tbl"):
            text = _table_markdown(Table(child, document))
        else:
            continue
        if text:
            blocks.append(text)

    markdown = normalize_text("\n\n".join(blocks))
    if len(markdown) < 50:
        raise DocumentError(f"{path.name} không có nội dung văn bản")
    logger.info("docx blocks=%d chars=%d", len(blocks), len(markdown))
    return [PageText(page_no=1, markdown=markdown, source="docx")]
