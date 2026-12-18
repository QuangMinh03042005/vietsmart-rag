"""Đọc PPTX: mỗi slide một "trang" (title, text, table)."""

import logging
from pathlib import Path
from typing import Any

from pptx import Presentation

from rag_core.errors import DocumentError
from rag_core.readers.base import PageText
from rag_core.text import normalize_text

logger = logging.getLogger(__name__)


def _shape_text(shape: Any) -> str:
    if not getattr(shape, "has_text_frame", False):
        return ""
    return "\n".join(
        paragraph.text.strip()
        for paragraph in shape.text_frame.paragraphs
        if paragraph.text.strip()  # type: ignore[attr-defined]
    )


def _table_markdown(table: Any) -> str:
    rows = [[cell.text.strip().replace("|", "\\|") for cell in row.cells] for row in table.rows]
    rows = [row for row in rows if any(row)]
    if not rows:
        return ""
    width = len(rows[0])
    return "\n".join(
        ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
        + ["| " + " | ".join(row) + " |" for row in rows[1:]]
    )


def read_pptx_pages(path: Path) -> list[PageText]:
    if not path.is_file():
        raise DocumentError(f"Không tìm thấy file PPTX: {path}")
    try:
        presentation = Presentation(str(path))
    except Exception as exc:
        raise DocumentError(f"Không đọc được {path.name}: {exc}") from exc

    pages: list[PageText] = []
    for number, slide in enumerate(presentation.slides, 1):
        blocks: list[str] = []
        title = slide.shapes.title
        if title is not None and title.has_text_frame:
            title_text = title.text_frame.text.strip()
            if title_text:
                blocks.append(f"# {title_text}")
        for shape in slide.shapes:
            if shape is title:
                continue
            if getattr(shape, "has_table", False):
                table = _table_markdown(shape.table)  # type: ignore[attr-defined]
                if table:
                    blocks.append(table)
                continue
            text = _shape_text(shape)
            if text:
                blocks.append(text)
        markdown = normalize_text("\n\n".join(blocks))
        if markdown:
            pages.append(PageText(page_no=number, markdown=markdown, source="pptx"))
    if not pages:
        raise DocumentError(f"{path.name} không có nội dung")
    logger.info("pptx slides=%d", len(pages))
    return pages
