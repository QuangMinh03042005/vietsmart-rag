"""Tách markdown của pymupdf4llm thành block có cấu trúc.

Tự viết bằng regex: markdown do pymupdf4llm sinh ra không nhất quán
(lúc có "#", lúc chỉ in đậm, có thẻ <mark>), nên không thể tin marker.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

# pymupdf4llm sinh block "picture text" chứa chữ bịa từ logo/con dấu -> bỏ cả khối
_PICTURE_TEXT_RE = re.compile(
    r"<!--\s*Start of picture text\s*-->.*?<!--\s*End of picture text\s*-->",
    re.DOTALL | re.IGNORECASE,
)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG_RE = re.compile(r"</?(?:mark|br|b|i|u|s|sup|sub|span|div|p|img)\b[^>]*>", re.IGNORECASE)
_MARKER_RE = re.compile(r"(?<!\w)[_*]+|[_*]+(?!\w)")
_HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s*")
_SPACES_RE = re.compile(r"[ \t\u00a0]+")
_CHAPTER_RE = re.compile(r"^chương\s+(?:[ivxlc]+|\d+)\b", re.IGNORECASE)
_ARTICLE_RE = re.compile(r"^điều\s+\d+\s*[.:]", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"^(?:\d+[.)]|[a-zđ]\))\s", re.IGNORECASE)


class BlockKind(StrEnum):
    CHAPTER = "chapter"
    ARTICLE = "article"
    CLAUSE = "clause"
    HEADING = "heading"
    TABLE = "table"
    PARAGRAPH = "paragraph"


@dataclass(frozen=True, slots=True)
class Block:
    kind: BlockKind
    text: str
    page_no: int


def clean_block(raw: str) -> str:
    """Bỏ comment HTML, thẻ, marker markdown; giữ cấu trúc bảng theo dòng."""
    text = _PICTURE_TEXT_RE.sub(" ", raw)
    text = _COMMENT_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = _HEADING_PREFIX_RE.sub("", raw_line.strip())
        line = _MARKER_RE.sub("", line).replace("`", "").strip()
        line = _SPACES_RE.sub(" ", line)
        if line:
            lines.append(line)
    if not lines:
        return ""
    separator = "\n" if lines[0].startswith("|") else " "
    return separator.join(lines)


def _classify(text: str, *, is_heading: bool, is_table: bool) -> BlockKind:
    if is_table:
        return BlockKind.TABLE
    if _CHAPTER_RE.match(text) and len(text) <= 80:
        return BlockKind.CHAPTER
    if _ARTICLE_RE.match(text):
        return BlockKind.ARTICLE
    if is_heading:
        return BlockKind.HEADING
    if _CLAUSE_RE.match(text):
        return BlockKind.CLAUSE
    return BlockKind.PARAGRAPH


def parse_page(markdown: str, page_no: int) -> list[Block]:
    """Chia một trang markdown thành các block đã phân loại."""
    blocks: list[Block] = []
    for raw in re.split(r"\n\s*\n", markdown):
        stripped = raw.strip()
        if not stripped:
            continue
        text = clean_block(stripped)
        if not text:
            continue
        kind = _classify(
            text,
            is_heading=stripped.startswith("#"),
            is_table=stripped.startswith("|"),
        )
        blocks.append(Block(kind=kind, text=text, page_no=page_no))
    return blocks
