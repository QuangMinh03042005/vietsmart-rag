"""Kiểu trang chuẩn hoá dùng chung cho mọi bộ đọc định dạng.

Chi tiết: docs/rag-core/formats.md
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PageText:
    page_no: int  # 1-based
    markdown: str
    source: str = "text"  # text | ocr | docx | xlsx | pptx | html | md | csv | txt | eml
    confidence: float = 1.0
    ocr_engine: str = ""
