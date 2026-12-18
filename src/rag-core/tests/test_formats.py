"""Test đọc DOCX/XLSX và dispatcher định dạng."""

import email.message
from pathlib import Path
from typing import Any

import docx
import openpyxl
import pytest
from pptx import Presentation

from rag_core.errors import DocumentError
from rag_core.readers.docx import read_docx_pages
from rag_core.readers.registry import read_document_pages
from rag_core.readers.xlsx import read_xlsx_pages


def _docx_file(path: Path) -> None:
    document = docx.Document()
    document.add_heading("Điều 1. Phạm vi điều chỉnh", level=1)
    document.add_paragraph("Quy chế này quy định về bảo vệ bí mật nhà nước.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "STT"
    table.cell(0, 1).text = "Nội dung"
    table.cell(1, 0).text = "1"
    table.cell(1, 1).text = "Bảo vệ bí mật"
    document.save(str(path))


def _xlsx_file(path: Path) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "Danh muc"
    sheet.append(["STT", "Nội dung"])
    sheet.append([1, "Bảo vệ bí mật"])
    extra = workbook.create_sheet("Ghi chu")
    extra.append(["Ghi chú"])
    extra.append(["Nội dung thêm"])
    workbook.save(path)


def test_docx_markdown_has_heading_and_table(tmp_path: Path) -> None:
    path = tmp_path / "a.docx"
    _docx_file(path)

    pages = read_docx_pages(path)

    assert len(pages) == 1
    assert pages[0].source == "docx"
    assert "# Điều 1. Phạm vi điều chỉnh" in pages[0].markdown
    assert "| STT | Nội dung |" in pages[0].markdown
    assert "| 1 | Bảo vệ bí mật |" in pages[0].markdown


def test_xlsx_markdown_one_page_per_sheet(tmp_path: Path) -> None:
    path = tmp_path / "a.xlsx"
    _xlsx_file(path)

    pages = read_xlsx_pages(path)

    assert [page.page_no for page in pages] == [1, 2]
    assert pages[0].source == "xlsx"
    assert "# Danh muc" in pages[0].markdown
    assert "| 1 | Bảo vệ bí mật |" in pages[0].markdown
    assert "# Ghi chu" in pages[1].markdown


def test_reader_dispatches_by_suffix(tmp_path: Path) -> None:
    docx_path = tmp_path / "a.docx"
    _docx_file(docx_path)
    xlsx_path = tmp_path / "a.xlsx"
    _xlsx_file(xlsx_path)

    assert read_document_pages(docx_path)[0].source == "docx"
    assert read_document_pages(xlsx_path)[0].source == "xlsx"


def test_reader_rejects_unknown_suffix(tmp_path: Path) -> None:
    path = tmp_path / "a.xyz"
    path.write_text("x", encoding="utf-8")

    with pytest.raises(DocumentError, match="chưa hỗ trợ"):
        read_document_pages(path)


def test_html_markdown_has_heading_and_table(tmp_path: Path) -> None:
    path = tmp_path / "a.html"
    path.write_text(
        "<html><body><nav>menu</nav>"
        "<h1>Điều 1. Phạm vi</h1><p>Nội dung bảo vệ bí mật nhà nước.</p>"
        "<table><tr><th>STT</th><th>Nội dung</th></tr>"
        "<tr><td>1</td><td>Bảo vệ</td></tr></table></body></html>",
        encoding="utf-8",
    )

    pages = read_document_pages(path)

    assert pages[0].source == "html"
    assert "# Điều 1. Phạm vi" in pages[0].markdown
    assert "| STT | Nội dung |" in pages[0].markdown
    assert "menu" not in pages[0].markdown


def test_read_html_drops_footnotes_when_wikipedia_markup(tmp_path: Path) -> None:
    path = tmp_path / "wiki.html"
    path.write_text(
        "<html><body><h1>TP. HCM</h1>"
        "<p>Dân số đạt 14 triệu người năm 2024"
        '<sup class="mw-ref reference"><a href="#c1">[1]</a></sup>'
        '<sup class="noprint Inline-Template">[cần dẫn nguồn]</sup>.</p>'
        "<h2>Tham khảo</h2>"
        '<ol class="references"><li>Nguồn tham khảo số một.</li></ol>'
        "</body></html>",
        encoding="utf-8",
    )

    pages = read_document_pages(path)
    joined = "\n".join(page.markdown for page in pages)

    assert "Dân số đạt 14 triệu người năm 2024." in joined
    assert "[1]" not in joined
    assert "cần dẫn nguồn" not in joined
    assert "Nguồn tham khảo số một" not in joined


def test_md_reader_splits_on_h1(tmp_path: Path) -> None:
    path = tmp_path / "a.md"
    path.write_text(
        "# Phần một\n\nNội dung phần một đủ dài để đọc.\n\n# Phần hai\n\nNội dung hai.",
        encoding="utf-8",
    )

    pages = read_document_pages(path)

    assert [page.page_no for page in pages] == [1, 2]
    assert pages[1].markdown.startswith("# Phần hai")


def test_csv_reader_makes_markdown_table(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    path.write_text("STT,Nội dung\n1,Bảo vệ bí mật\n", encoding="utf-8")

    pages = read_document_pages(path)

    assert pages[0].source == "csv"
    assert "| STT | Nội dung |" in pages[0].markdown


def test_txt_and_eml_readers(tmp_path: Path) -> None:
    txt = tmp_path / "a.txt"
    txt.write_text("Nội dung văn bản thuần đủ dài để vượt ngưỡng tối thiểu.", encoding="utf-8")
    assert read_document_pages(txt)[0].source == "txt"

    message = email.message.EmailMessage()
    message["Subject"] = "Báo cáo"
    message.set_content("Nội dung email bảo vệ bí mật nhà nước.")
    eml = tmp_path / "a.eml"
    eml.write_bytes(message.as_bytes())
    pages = read_document_pages(eml)
    assert pages[0].source == "eml"
    assert "Báo cáo" in pages[0].markdown


def test_pptx_reader_slide_per_page(tmp_path: Path) -> None:
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    title: Any = slide.shapes.title
    body: Any = slide.placeholders[1]
    title.text = "Điều 1. Phạm vi"
    body.text = "Nội dung bảo vệ bí mật nhà nước."
    path = tmp_path / "a.pptx"
    presentation.save(str(path))

    pages = read_document_pages(path)

    assert pages[0].source == "pptx"
    assert "# Điều 1. Phạm vi" in pages[0].markdown
