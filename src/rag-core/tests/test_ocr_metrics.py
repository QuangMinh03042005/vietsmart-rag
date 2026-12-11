"""Test metric OCR (CER/WER)."""

from rag_core.ocr.metrics import cer, edit_distance, normalize_for_ocr, wer


def test_edit_distance_basic() -> None:
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("abc", "abd") == 1
    assert edit_distance("", "ab") == 2
    assert edit_distance(["a", "b"], ["a"]) == 1


def test_normalize_for_ocr_collapses_whitespace() -> None:
    assert normalize_for_ocr("  Điều  1.\n\nPhạm vi  ") == "Điều 1. Phạm vi"


def test_cer_and_wer() -> None:
    assert cer("Điều 16", "Điều 16") == 0.0
    assert cer("abc", "abd") == 1 / 3
    assert cer("", "") == 0.0
    assert cer("", "x") == 1.0
    assert wer("a b c", "a c") == 1 / 3
    assert wer("a b", "a b") == 0.0
