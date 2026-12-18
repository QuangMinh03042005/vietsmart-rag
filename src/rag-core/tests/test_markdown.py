"""Test bộ tách markdown tự viết."""

from rag_core.chunking.markdown import BlockKind, clean_block, parse_page


def test_clean_block_drops_markers_and_tags() -> None:
    assert clean_block("# **<mark>Chương III</mark>**") == "Chương III"
    assert clean_block("**Điều 2. Đối tượng điều chỉnh**") == "Điều 2. Đối tượng điều chỉnh"


def test_clean_block_drops_picture_text_block() -> None:
    raw = "<!-- Start of picture text -->LPN= a<br>rác<!-- End of picture text -->"
    assert clean_block(raw) == ""


def test_parse_page_classifies_structure() -> None:
    markdown = "\n\n".join(
        [
            "# **QUYẾT ĐỊNH**",
            "# **Chương I**",
            "**Điều 2. Đối tượng điều chỉnh**",
            "Điều 18. Điều chỉnh độ mật",
            "1. Các sở, ban, ngành thuộc Ủy ban nhân dân Thành phố.",
            "Chương trình hành động của Thành phố.",
            "| STT | Nội dung |\n| 1 | Bảo vệ |",
        ]
    )
    kinds = [block.kind for block in parse_page(markdown, 5)]

    assert kinds == [
        BlockKind.HEADING,
        BlockKind.CHAPTER,
        BlockKind.ARTICLE,
        BlockKind.ARTICLE,
        BlockKind.CLAUSE,
        BlockKind.PARAGRAPH,
        BlockKind.TABLE,
    ]
    assert all(block.page_no == 5 for block in parse_page(markdown, 5))


def test_parse_page_keeps_table_lines_together() -> None:
    blocks = parse_page("| STT | Nội dung |\n| 1 | Bảo vệ bí mật |", 1)
    assert blocks[0].kind is BlockKind.TABLE
    assert blocks[0].text == "| STT | Nội dung |\n| 1 | Bảo vệ bí mật |"
