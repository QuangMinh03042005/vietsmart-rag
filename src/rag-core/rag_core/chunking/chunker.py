"""Gom block markdown thành chunk theo cấu trúc văn bản pháp quy.

Chi tiết state machine và quy tắc cắt: docs/rag-core/chunker.md
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from rag_core.chunking.markdown import Block, BlockKind, parse_page
from rag_core.readers.base import PageText

DEFAULT_MAX_CHARS = 1200
DEFAULT_OVERLAP_CHARS = 150
DEFAULT_MIN_CHARS = 30
MAX_TABLE_CHARS = 6000

_CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[.;:])\s+(?=(?:\d+[.)]|[a-zđ]\))\s)")
_SENTENCE_RE = re.compile(r"(?<=[.;:!?])\s+")


@dataclass(frozen=True, slots=True)
class Chunk:
    ordinal: int
    text: str
    page_from: int
    page_to: int
    section_path: str
    document: str = ""
    document_id: str = ""
    verified: bool = True
    confidence: float = 1.0
    tags: tuple[str, ...] = ()


@dataclass(slots=True)
class _Collector:
    """Gom các block thành chunk, cắt theo kích thước và giữ overlap."""

    max_chars: int
    overlap_chars: int
    min_chars: int
    section: str = ""
    document: str = ""
    chunks: list[Chunk] = field(default_factory=list)
    parts: list[tuple[str, int]] = field(default_factory=list)
    size: int = 0

    def add(self, text: str, page_no: int) -> None:
        text = text.strip()
        if not text:
            return
        if self.parts and self.size + len(text) + 1 > self.max_chars:
            self.flush(keep_overlap=True)
        self.parts.append((text, page_no))
        self.size += len(text) + 1

    def flush(self, *, keep_overlap: bool) -> None:
        if not self.parts:
            return
        text = "\n".join(part for part, _ in self.parts).strip()
        if len(text) >= self.min_chars:
            self.chunks.append(
                Chunk(
                    ordinal=len(self.chunks),
                    text=text,
                    page_from=self.parts[0][1],
                    page_to=self.parts[-1][1],
                    section_path=self.section,
                    document=self.document,
                )
            )
        keep = self._overlap_parts() if keep_overlap else []
        self.parts = keep
        self.size = sum(len(part) + 1 for part, _ in keep)

    def _overlap_parts(self) -> list[tuple[str, int]]:
        kept: list[tuple[str, int]] = []
        total = 0
        for part, page_no in reversed(self.parts[-2:]):
            if total + len(part) > self.overlap_chars:
                break
            kept.insert(0, (part, page_no))
            total += len(part)
        return kept


def _pack(pieces: list[str], max_chars: int) -> list[str]:
    """Ghép các mảnh nhỏ thành đoạn <= max_chars, cắt cứng nếu một mảnh quá dài."""
    packed: list[str] = []
    buffer = ""
    for piece in pieces:
        for start in range(0, len(piece), max_chars):
            chunk_part = piece[start : start + max_chars]
            if buffer and len(buffer) + 1 + len(chunk_part) > max_chars:
                packed.append(buffer)
                buffer = chunk_part
            else:
                buffer = f"{buffer} {chunk_part}".strip() if buffer else chunk_part
    if buffer:
        packed.append(buffer)
    return packed or [""]


def _split_table(text: str, max_chars: int) -> list[str]:
    """Bảng dài bị cắt theo dòng, lặp lại dòng header để giữ ngữ nghĩa."""
    if len(text) <= max_chars:
        return [text]
    lines = text.split("\n")
    header = lines[:2] if len(lines) > 2 else lines[:1]
    header_size = sum(len(line) + 1 for line in header)
    pieces: list[str] = []
    buffer: list[str] = list(header)
    size = header_size
    for line in lines[len(header) :]:
        if size + len(line) + 1 > max_chars and len(buffer) > len(header):
            pieces.append("\n".join(buffer))
            buffer = list(header)
            size = header_size
        buffer.append(line)
        size += len(line) + 1
    pieces.append("\n".join(buffer))
    # một dòng bảng quá dài (ô lớn) vẫn phải bị cắt cứng để không vượt giới hạn model
    capped: list[str] = []
    for piece in pieces:
        for start in range(0, len(piece), max_chars):
            capped.append(piece[start : start + max_chars])
    return capped


def _split_oversize(block: Block, max_chars: int) -> list[str]:
    if block.kind is BlockKind.TABLE:
        return _split_table(block.text, MAX_TABLE_CHARS)
    if len(block.text) <= max_chars:
        return [block.text]
    pieces = _CLAUSE_BOUNDARY_RE.split(block.text)
    if len(pieces) == 1:
        pieces = _SENTENCE_RE.split(block.text)
    return _pack(pieces, max_chars)


def _iter_blocks(pages: Sequence[PageText]) -> Iterator[Block]:
    for page in pages:
        yield from parse_page(page.markdown, page.page_no)


def build_embed_text(chunk: Chunk, title: str) -> str:
    """Ghép tiêu đề + vị trí vào text đem đi embed để tăng recall."""
    header = " | ".join(part for part in (title.strip(), chunk.section_path) if part)
    return f"{header}\n{chunk.text}" if header else chunk.text


def chunk_document(
    pages: Sequence[PageText],
    *,
    title: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[Chunk]:
    """Chunk toàn tài liệu theo Chương/Điều, cắt tại ranh giới khoản."""
    collector = _Collector(
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        min_chars=min_chars,
        section=title or "Toàn văn",
        document=title,
    )
    chapter = ""
    has_chapter_title = False
    prev_kind: BlockKind | None = None

    for block in _iter_blocks(pages):
        kind = block.kind
        if kind is BlockKind.CHAPTER:
            collector.flush(keep_overlap=False)
            chapter, has_chapter_title = block.text, False
            collector.section = chapter
        elif kind is BlockKind.HEADING and prev_kind is BlockKind.CHAPTER and not has_chapter_title:
            chapter = f"{chapter} - {block.text}"
            has_chapter_title = True
            collector.section = chapter
        elif kind is BlockKind.ARTICLE:
            collector.flush(keep_overlap=False)
            collector.section = f"{chapter} > {block.text}" if chapter else block.text
            collector.add(block.text, block.page_no)
        else:
            for piece in _split_oversize(block, max_chars):
                collector.add(piece, block.page_no)
        prev_kind = kind

    collector.flush(keep_overlap=False)
    return collector.chunks
