"""Chọn reader theo định dạng: PDF, DOCX, XLSX.

Chi tiết: docs/rag-core/formats.md
"""

import logging
from pathlib import Path

from rag_core.config import Settings
from rag_core.docx import read_docx_pages
from rag_core.errors import DocumentError
from rag_core.pdf import PageText, read_pdf_pages
from rag_core.xlsx import read_xlsx_pages

logger = logging.getLogger(__name__)
SUPPORTED_SUFFIXES = {".pdf", ".docx", ".xlsx"}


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
    if suffix == ".docx":
        return read_docx_pages(path)
    if suffix == ".xlsx":
        return read_xlsx_pages(path)
    raise DocumentError(f"Định dạng chưa hỗ trợ: {suffix or path.name}")
