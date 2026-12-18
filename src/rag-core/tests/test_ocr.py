"""Test lớp OCR: ghép markdown, factory, PDF scan với engine giả."""

from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest

from rag_core.config import get_settings
from rag_core.ocr.base import OcrLine, lines_to_markdown, mean_confidence
from rag_core.ocr.factory import get_engine
from rag_core.readers.pdf import PdfTextError, read_pdf_pages


def test_lines_to_markdown_joins_blocks() -> None:
    lines = [
        OcrLine("Điều 1. Phạm vi", (0, 0, 1, 1), 0.9),
        OcrLine("   ", (0, 0, 0, 0), 0.0),
        OcrLine("Nội dung", (0, 0, 1, 1), 0.8),
    ]

    assert lines_to_markdown(lines) == "Điều 1. Phạm vi\n\nNội dung"
    assert mean_confidence(lines) == pytest.approx(0.85)


def test_factory_none_and_unknown() -> None:
    settings = replace(get_settings(), ocr_engine="none")
    assert get_engine(settings) is None

    with pytest.raises(ValueError, match="không hỗ trợ"):
        get_engine(replace(settings, ocr_engine="magic"))


class _FakeEngine:
    name = "fake"

    def read_page(self, image: object) -> list[OcrLine]:
        return [
            OcrLine("Điều 1. Phạm vi điều chỉnh " * 8, (0, 0, 10, 10), 0.9),
            OcrLine("Nội dung bảo vệ bí mật nhà nước.", (0, 11, 10, 20), 0.7),
        ]


def _image_pdf(path: Path) -> None:
    document = pymupdf.open()
    page = document.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 200, 200), color=(0, 0, 0), fill=(1, 1, 1))
    document.save(path)
    document.close()


def test_read_pdf_pages_ocr_with_fake_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "scan.pdf"
    _image_pdf(pdf)
    settings = replace(
        get_settings(),
        ocr_engine="surya",
        ocr_dpi=72,
        ocr_min_page_chars=10,
        ocr_max_pages=10,
        keep_page_images=True,
        pages_dir=tmp_path / "pages",
    )
    monkeypatch.setattr("rag_core.readers.pdf.get_engine", lambda _settings: _FakeEngine())

    pages = read_pdf_pages(pdf, ocr=True, settings=settings)

    assert pages[0].source == "ocr"
    assert pages[0].ocr_engine == "fake"
    assert pages[0].confidence == pytest.approx(0.8)
    assert "Điều 1" in pages[0].markdown
    assert list((tmp_path / "pages").rglob("p0001.png"))


def test_read_pdf_pages_requires_ocr(tmp_path: Path) -> None:
    pdf = tmp_path / "scan.pdf"
    _image_pdf(pdf)
    settings = replace(get_settings(), ocr_min_page_chars=10)

    with pytest.raises(PdfTextError, match="Bật OCR"):
        read_pdf_pages(pdf, ocr=False, settings=settings)
