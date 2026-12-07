"""Chạy doctest trong docstring của app.text (ví dụ >>> phải luôn đúng)."""

import doctest

from rag_core import text


def test_text_doctests_pass() -> None:
    result = doctest.testmod(text, verbose=False)
    assert result.failed == 0
    assert result.attempted >= 7
