"""Đọc Markdown, chia "trang" theo heading cấp 1.

Chi tiết: docs/rag-core/formats.md
"""

import logging
import re
from pathlib import Path

from rag_core.errors import DocumentError
from rag_core.readers.base import PageText
from rag_core.text import normalize_text

logger = logging.getLogger(__name__)


def read_md_pages(path: Path) -> list[PageText]:
    if not path.is_file():
        raise DocumentError(f"Không tìm thấy file Markdown: {path}")
    text = normalize_text(path.read_text(encoding="utf-8", errors="replace"))
    if len(text) < 20:
        raise DocumentError(f"{path.name} không có nội dung")

    sections = re.split(r"(?m)^# ", text)
    bodies = [section for section in sections if section.strip()]
    pages = [
        PageText(
            page_no=index,
            markdown=normalize_text("# " + body if not body.startswith("# ") else body),
            source="md",
        )
        for index, body in enumerate(bodies, 1)
    ]
    logger.info("md pages=%d", len(pages))
    return pages
