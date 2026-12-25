"""Xử lý lịch sử hội thoại nhiều lượt và viết lại câu hỏi nối tiếp.

Chi tiết: docs/rag-core/answer.md
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rag_core.answer import llm

logger = logging.getLogger(__name__)

MAX_HISTORY_TURNS = 6
MAX_TURN_CHARS = 600
_VALID_ROLES = {"user", "assistant"}

_REWRITE_SYSTEM_PROMPT = (
    "Bạn viết lại câu hỏi nối tiếp của người dùng thành MỘT câu hỏi tra cứu tiếng Việt độc lập, "
    "đầy đủ chủ ngữ/đối tượng dựa trên LỊCH SỬ HỘI THOẠI.\n"
    "- KHÔNG trả lời câu hỏi, KHÔNG giải thích, KHÔNG thêm dấu ngoặc kép.\n"
    "- Nếu câu hỏi mới đã đầy đủ và độc lập, giữ nguyên câu hỏi đó.\n"
    "- Trả về đúng một dòng duy nhất."
)


@dataclass(frozen=True, slots=True)
class HistoryTurn:
    role: str  # "user" | "assistant"
    content: str


def trim_history(history: Sequence[HistoryTurn]) -> list[HistoryTurn]:
    """Giữ tối đa MAX_HISTORY_TURNS lượt hợp lệ gần nhất và cắt độ dài từng lượt."""
    valid = [
        HistoryTurn(role=turn.role, content=turn.content.strip()[:MAX_TURN_CHARS])
        for turn in history
        if turn.role in _VALID_ROLES and turn.content.strip()
    ]
    return valid[-MAX_HISTORY_TURNS:]


def format_history_block(history: Sequence[HistoryTurn]) -> str:
    """Định dạng khối lịch sử ngắn gọn để đưa vào prompt."""
    trimmed = trim_history(history)
    if not trimmed:
        return ""
    lines = [
        f"{'Người dùng' if turn.role == 'user' else 'Trợ lý'}: {turn.content}" for turn in trimmed
    ]
    return "\n".join(lines)


def rewrite_query(
    question: str,
    history: Sequence[HistoryTurn],
    *,
    chat_fn: Callable[[list[dict[str, str]]], str] | None = None,
) -> tuple[str, str | None]:
    """Viết lại câu hỏi nối tiếp để retrieve; trả (search_query, rewritten_or_none)."""
    cleaned = question.strip()
    block = format_history_block(history)
    if not block:
        return cleaned, None
    messages = [
        {"role": "system", "content": _REWRITE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"LỊCH SỬ HỘI THOẠI\n{block}\n\nCÂU HỎI MỚI: {cleaned}",
        },
    ]
    try:
        rewritten = (chat_fn or llm.chat)(messages).strip().splitlines()[0].strip(" \"'")
    except (llm.LlmError, IndexError) as exc:
        logger.warning("bỏ qua viết lại câu hỏi nối tiếp: %s", exc)
        return cleaned, None
    if not rewritten or rewritten.lower() == cleaned.lower():
        return cleaned, None
    return rewritten, rewritten
