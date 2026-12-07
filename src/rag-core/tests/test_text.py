"""Test chuẩn hoá văn bản."""

import unicodedata

from rag_core.text import is_all_caps, normalize_text, strip_diacritics, tokenize


def empty_nfd(text: str) -> str:
    """Trả bản NFD để kiểm tra normalize_text thật sự chuẩn hoá."""
    return unicodedata.normalize("NFD", text)


def test_normalize_text_removes_invisible_and_collapses_spaces() -> None:
    raw = "\u200bQuyết  định\u00ad\r\n\n\n\nĐiều 1 "
    assert normalize_text(raw) == "Quyết định\n\nĐiều 1"


def test_normalize_text_converts_nfd_to_nfc() -> None:
    nfd = empty_nfd("Quyết định")
    output = normalize_text(nfd)
    assert output == "Quyết định"
    assert output != nfd


def test_strip_diacritics_handles_d_stroke() -> None:
    assert strip_diacritics("Điều 1. Quyết định") == "Dieu 1. Quyet dinh"


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("Điều 1, Quyết định!") == ["dieu", "1", "quyet", "dinh"]


def test_is_all_caps_ignores_digits_and_symbols() -> None:
    assert is_all_caps("CHƯƠNG II - QUY ĐỊNH CHUNG")
    assert not is_all_caps("Chương II")
    assert not is_all_caps("123 -")
