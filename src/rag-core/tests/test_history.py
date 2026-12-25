"""Test lịch sử hội thoại nhiều lượt và viết lại câu hỏi nối tiếp."""

from rag_core.answer import llm
from rag_core.answer.history import (
    MAX_HISTORY_TURNS,
    MAX_TURN_CHARS,
    HistoryTurn,
    format_history_block,
    rewrite_query,
    trim_history,
)


def test_trim_history_filters_roles_and_caps_length() -> None:
    history = [
        HistoryTurn(role="system", content="bỏ qua"),
        HistoryTurn(role="user", content="   "),
        *[
            HistoryTurn(role="user" if i % 2 == 0 else "assistant", content=f"t{i}" * 400)
            for i in range(10)
        ],
    ]
    trimmed = trim_history(history)
    assert len(trimmed) == MAX_HISTORY_TURNS
    assert all(turn.role in {"user", "assistant"} for turn in trimmed)
    assert all(len(turn.content) <= MAX_TURN_CHARS for turn in trimmed)
    assert trimmed[0].content.startswith("t4")


def test_rewrite_query_skips_llm_when_history_empty() -> None:
    called = False

    def fake_chat(messages: list[dict[str, str]]) -> str:
        nonlocal called
        called = True
        return "không được gọi"

    search_q, rewritten = rewrite_query("  Thời hạn bảo vệ?  ", [], chat_fn=fake_chat)
    assert not called
    assert search_q == "Thời hạn bảo vệ?"
    assert rewritten is None
    assert format_history_block([]) == ""


def test_rewrite_query_rewrites_and_strips_quotes() -> None:
    seen: list[dict[str, str]] = []

    def fake_chat(messages: list[dict[str, str]]) -> str:
        seen.extend(messages)
        return '"Hành vi nào bị nghiêm cấm trong Quy chế bảo vệ bí mật nhà nước?"\ngiải thích thêm'

    history = [
        HistoryTurn("user", "Quy chế bảo vệ bí mật nhà nước áp dụng cho ai?"),
        HistoryTurn("assistant", "Áp dụng cho cơ quan, đơn vị liên quan."),
    ]
    search_q, rewritten = rewrite_query("Còn hành vi nào bị cấm?", history, chat_fn=fake_chat)
    assert "LỊCH SỬ HỘI THOẠI" in seen[-1]["content"]
    assert search_q == "Hành vi nào bị nghiêm cấm trong Quy chế bảo vệ bí mật nhà nước?"
    assert rewritten == search_q


def test_rewrite_query_falls_back_on_llm_error() -> None:
    def failing_chat(messages: list[dict[str, str]]) -> str:
        raise llm.LlmError("timeout")

    history = [HistoryTurn("user", "Câu hỏi trước")]
    search_q, rewritten = rewrite_query("Còn mức phạt?", history, chat_fn=failing_chat)
    assert search_q == "Còn mức phạt?"
    assert rewritten is None
