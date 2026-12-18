"""Đọc HTML thành markdown, chia "trang" theo heading cấp 1-2.

Chi tiết: docs/rag-core/formats.md
"""

import logging
from pathlib import Path
from typing import Any

from lxml import html as lxml_html

from rag_core.errors import DocumentError
from rag_core.readers.base import PageText
from rag_core.text import normalize_text

logger = logging.getLogger(__name__)
_SKIP_TAGS = ("script", "style", "nav", "footer", "aside", "form", "noscript", "iframe")
# footnote [n] của Wikipedia trùng định dạng trích dẫn [n] của rag → LLM chép nhầm số
_SKIP_XPATHS = (
    "//sup[contains(@class,'reference')]",
    "//sup[contains(@class,'noprint')]",
    "//ol[contains(@class,'references')]",
)


def _text(element: Any) -> str:
    return " ".join(element.text_content().split())


def _table_markdown(table: Any) -> str:
    rows: list[str] = []
    for row in table.iter("tr"):
        cells = [_text(cell).replace("|", "\\|") for cell in row.iter("td", "th")]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    if not rows:
        return ""
    width = rows[0].count("|") - 1
    return "\n".join([rows[0], "|" + "---|" * width, *rows[1:]])


def _blocks(root: Any) -> list[tuple[int, str]]:
    nodes = root.xpath(".//h1|.//h2|.//h3|.//h4|.//h5|.//h6|.//p|.//li|.//table|.//pre")
    blocks: list[tuple[int, str]] = []
    for node in nodes:
        tag = node.tag.lower()
        if tag in {"p", "li"} and node.xpath("ancestor::li|ancestor::table"):
            continue
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = int(tag[1])
            text = _text(node)
            if text:
                blocks.append((level, f"{'#' * level} {text}"))
        elif tag == "table":
            table = _table_markdown(node)
            if table:
                blocks.append((0, table))
        else:
            text = _text(node)
            if text:
                blocks.append((0, text))
    return blocks


def read_html_pages(path: Path) -> list[PageText]:
    if not path.is_file():
        raise DocumentError(f"Không tìm thấy file HTML: {path}")
    try:
        # đọc UTF-8 trước để lxml không đoán sai encoding khi thiếu <meta charset>
        root = lxml_html.fromstring(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        raise DocumentError(f"Không đọc được {path.name}: {exc}") from exc
    for tag in _SKIP_TAGS:
        for node in root.xpath(f"//{tag}"):
            node.drop_tree()
    for xpath in _SKIP_XPATHS:
        for node in root.xpath(xpath):
            node.drop_tree()

    blocks = _blocks(root)
    if not blocks:
        raise DocumentError(f"{path.name} không có nội dung văn bản")

    pages: list[str] = []
    current: list[str] = []
    for level, text in blocks:
        if level in {1, 2} and current:
            pages.append("\n\n".join(current))
            current = []
        current.append(text)
    if current:
        pages.append("\n\n".join(current))

    result = [
        PageText(page_no=index, markdown=normalize_text(body), source="html")
        for index, body in enumerate(pages, 1)
        if normalize_text(body)
    ]
    if not result:
        raise DocumentError(f"{path.name} không có nội dung văn bản")
    logger.info("html pages=%d", len(result))
    return result
