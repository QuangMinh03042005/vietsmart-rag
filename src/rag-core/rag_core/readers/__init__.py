"""Các bộ đọc đa định dạng trả về list[PageText]."""

from rag_core.readers.base import PageText
from rag_core.readers.registry import SUPPORTED_SUFFIXES, read_document_pages

__all__ = ["SUPPORTED_SUFFIXES", "PageText", "read_document_pages"]
