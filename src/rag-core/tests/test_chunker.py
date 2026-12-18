"""Test chunker theo cấu trúc Chương/Điều."""

from rag_core.chunking.chunker import build_embed_text, chunk_document
from rag_core.readers.base import PageText

DOC = """# QUY CHẾ

# Chương I

# QUY ĐỊNH CHUNG

# Điều 1. Phạm vi điều chỉnh

Quy chế này quy định về bảo vệ bí mật nhà nước trên địa bàn Thành phố.

Điều 2. Đối tượng điều chỉnh

Quy chế này áp dụng đối với các cơ quan, đơn vị, địa phương.
"""


def test_chunk_groups_by_article_with_section_path() -> None:
    chunks = chunk_document([PageText(page_no=1, markdown=DOC)], title="Quy chế")

    assert len(chunks) == 2
    assert chunks[0].section_path == ("Chương I - QUY ĐỊNH CHUNG > Điều 1. Phạm vi điều chỉnh")
    assert "Quy chế này quy định" in chunks[0].text
    assert chunks[1].section_path.endswith("Điều 2. Đối tượng điều chỉnh")
    assert [chunk.ordinal for chunk in chunks] == [0, 1]
    assert {chunk.document for chunk in chunks} == {"Quy chế"}


def test_chunk_tracks_page_range_across_pages() -> None:
    pages = [
        PageText(
            page_no=1, markdown="Điều 3. Trách nhiệm thi hành\n\nChánh Văn phòng có trách nhiệm"
        ),
        PageText(page_no=2, markdown="thi hành Quy chế này trên địa bàn Thành phố."),
    ]
    chunks = chunk_document(pages)

    assert len(chunks) == 1
    assert (chunks[0].page_from, chunks[0].page_to) == (1, 2)


def test_chunk_splits_long_article_at_clause_boundary_with_overlap() -> None:
    clauses = [
        f"{index}. Nội dung khoản thứ {index} " + "quy định chi tiết." * 3 for index in range(1, 13)
    ]
    markdown = "Điều 4. Quy định dài\n\n" + "\n\n".join(clauses)
    chunks = chunk_document([PageText(page_no=1, markdown=markdown)], max_chars=400, min_chars=30)

    assert len(chunks) >= 3
    assert all(len(chunk.text) <= 400 for chunk in chunks)
    first_line_of_second = chunks[1].text.split("\n")[0]
    assert first_line_of_second in chunks[0].text


def test_chunk_keeps_table_intact() -> None:
    rows = [f"| {index} | Nội dung dòng {index} chi tiết |" for index in range(1, 40)]
    markdown = "| STT | Nội dung |\n" + "\n".join(rows)
    chunks = chunk_document([PageText(page_no=1, markdown=markdown)], max_chars=200)

    assert len(chunks) == 1
    assert len(chunks[0].text) > 200


def test_chunk_drops_content_shorter_than_min_chars() -> None:
    pages = [PageText(page_no=1, markdown="Điều 9. A\n\nNgắn.")]
    assert chunk_document(pages, min_chars=30) == []


def test_build_embed_text_prefixes_title_and_section() -> None:
    chunks = chunk_document([PageText(page_no=1, markdown=DOC)], title="Quy chế")
    embed_text = build_embed_text(chunks[0], "Quy chế bảo vệ")

    assert embed_text.startswith("Quy chế bảo vệ | Chương I - QUY ĐỊNH CHUNG > Điều 1.")
    assert chunks[0].text in embed_text


def test_long_table_split_keeps_repeated_header() -> None:
    header = "| STT | Nội dung |"
    rows = [f"| {index} | " + "nội dung dài " * 8 + "|" for index in range(1, 120)]
    markdown = "\n".join([header, "| --- | --- |", *rows])

    chunks = chunk_document([PageText(page_no=1, markdown=markdown)], max_chars=1200)

    assert len(chunks) >= 2
    assert all(chunk.text.startswith(header) for chunk in chunks)
    joined = "\n".join(chunk.text for chunk in chunks)
    assert all(f"| {index} |" in joined for index in range(1, 120))
