"""Dựng ngữ cảnh, prompt và kiểm tra trích dẫn [n] cho answer/rag.py.

Chi tiết: docs/rag-core/answer.md
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag_core.answer.history import HistoryTurn, format_history_block
from rag_core.search.index import SearchHit

REFUSAL_MARKER = "KHÔNG_TÌM_THẤY"
SNIPPET_CHARS = 200
MAX_CITATION_INDEX = 50
_CITATION_RE = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = (
    "Bạn là trợ lý tra cứu văn bản pháp quy Việt Nam. Chỉ dùng NGỮ CẢNH được cung cấp.\n"
    "- Trả lời ngắn gọn, đúng câu hỏi, bằng tiếng Việt.\n"
    "- Sau mỗi ý phải ghi nguồn dạng [n] theo số ghi trong ngữ cảnh.\n"
    "- Không suy đoán ngoài ngữ cảnh, không bịa số hiệu hay ngày tháng.\n"
    '- Nếu nguồn ghi "scan" (bản chụp, độ tin cậy thấp), nói rõ điều đó khi trích dẫn.\n'
    f"- Nếu ngữ cảnh không chứa câu trả lời, trả đúng một dòng: {REFUSAL_MARKER}"
)


@dataclass(frozen=True, slots=True)
class Citation:
    index: int
    document: str
    section_path: str
    page_from: int
    page_to: int
    snippet: str
    verified: bool = True
    tags: tuple[str, ...] = ()


def build_context(hits: Sequence[SearchHit], max_chars: int) -> str:
    """Ghép chunk thành ngữ cảnh có số [n], tôn trọng ngân sách ký tự."""
    blocks: list[str] = []
    budget = max_chars
    for hit in hits:
        chunk = hit.chunk
        quality = "" if chunk.verified else f" | scan, tin cậy {chunk.confidence:.2f}"
        header = (
            f"[{hit.rank}] ({chunk.document} | {chunk.section_path} | "
            f"tr.{chunk.page_from}-{chunk.page_to}{quality})"
        )
        if budget - len(header) <= 0:
            break
        text = chunk.text[: max(budget - len(header), 0)]
        blocks.append(f"{header}\n{text}")
        budget -= len(header) + len(text)
    return "\n\n".join(blocks)


def build_prompt(
    question: str,
    hits: Sequence[SearchHit],
    max_chars: int,
    history: Sequence[HistoryTurn] = (),
) -> list[dict[str, str]]:
    """Tạo messages system/user kèm ngữ cảnh và lịch sử hội thoại rút gọn (nếu có)."""
    context = build_context(hits, max_chars)
    history_block = format_history_block(history)
    prefix = f"LỊCH SỬ HỘI THOẠI\n{history_block}\n\n" if history_block else ""
    user = f"NGỮ CẢNH\n{context}\n\n{prefix}CÂU HỎI: {question.strip()}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def build_citations(hits: Sequence[SearchHit]) -> tuple[Citation, ...]:
    """Chuyển danh sách SearchHit thành tuple Citation để trả API/CLI."""
    return tuple(
        Citation(
            index=hit.rank,
            document=hit.chunk.document,
            section_path=hit.chunk.section_path,
            page_from=hit.chunk.page_from,
            page_to=hit.chunk.page_to,
            snippet=hit.chunk.text.replace("\n", " ")[:SNIPPET_CHARS],
            verified=hit.chunk.verified,
            tags=hit.chunk.tags,
        )
        for hit in hits
    )


def cited_indices(text: str) -> list[int]:
    """Các số [n] hợp lệ (1..MAX_CITATION_INDEX) trong câu trả lời, giữ thứ tự."""
    return [int(v) for v in _CITATION_RE.findall(text) if 1 <= int(v) <= MAX_CITATION_INDEX]


def citation_problem(text: str, hit_count: int) -> str | None:
    """Trả mã lỗi nếu câu trả lời không dùng [n] hoặc dùng số ngoài phạm vi."""
    citations = cited_indices(text)
    if not citations:
        return "no_citation"
    if any(index > hit_count for index in citations):
        return "bad_citation"
    return None
