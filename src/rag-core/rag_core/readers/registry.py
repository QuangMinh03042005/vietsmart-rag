"""Chọn reader theo định dạng tài liệu.

Chi tiết: docs/rag-core/formats.md
"""

import logging
from pathlib import Path

from rag_core.config import Settings
from rag_core.errors import DocumentError
from rag_core.readers.base import PageText
from rag_core.readers.csv_reader import read_csv_pages
from rag_core.readers.docx import read_docx_pages
from rag_core.readers.eml import read_eml_pages
from rag_core.readers.html import read_html_pages
from rag_core.readers.md import read_md_pages
from rag_core.readers.pdf import read_pdf_pages
from rag_core.readers.pptx import read_pptx_pages
from rag_core.readers.txt import read_txt_pages
from rag_core.readers.xlsx import read_xlsx_pages

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".pptx",
    ".html",
    ".htm",
    ".md",
    ".csv",
    ".txt",
    ".eml",
}


def read_document_pages(
    path: Path,
    *,
    ocr: bool = False,
    force_ocr: bool = False,
    settings: Settings | None = None,
) -> list[PageText]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf_pages(path, ocr=ocr, force_ocr=force_ocr, settings=settings)
    readers = {
        ".docx": read_docx_pages,
        ".xlsx": read_xlsx_pages,
        ".pptx": read_pptx_pages,
        ".html": read_html_pages,
        ".htm": read_html_pages,
        ".md": read_md_pages,
        ".csv": read_csv_pages,
        ".txt": read_txt_pages,
        ".eml": read_eml_pages,
    }
    reader = readers.get(suffix)
    if reader is None:
        raise DocumentError(f"Định dạng chưa hỗ trợ: {suffix or path.name}")
    return reader(path)
