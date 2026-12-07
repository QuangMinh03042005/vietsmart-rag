"""Chuẩn hoá văn bản tiếng Việt: NFC, bỏ dấu, tokenize.

Mọi hàm ở đây đều thuần (không I/O) để test và tái sử dụng dễ dàng.
Ví dụ trong docstring là doctest thật, được chạy bởi tests/test_text_doctest.py.
"""

import re
import unicodedata

_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\ufeff"), None)
_SPACES_RE = re.compile(r"[ \t\u00a0]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    """Đưa văn bản về NFC, bỏ ký tự vô hình, gọn khoảng trắng.

    >>> normalize_text("  Quyết  định\\t số 6656 ")
    'Quyết định số 6656'
    >>> normalize_text("A\\r\\n\\r\\n\\r\\nB")
    'A\\n\\nB'
    """
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_INVISIBLE)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANK_LINES_RE.sub("\n\n", text).strip()


def strip_diacritics(text: str) -> str:
    """Bỏ dấu tiếng Việt, giữ nguyên chữ hoa/thường (đ/Đ không phải dấu tổ hợp).

    >>> strip_diacritics("Điều chỉnh độ mật")
    'Dieu chinh do mat'
    >>> strip_diacritics("Quyết định số 6656/QĐ-UBND")
    'Quyet dinh so 6656/QD-UBND'
    """
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return without_marks.replace("đ", "d").replace("Đ", "D")


def tokenize(text: str) -> list[str]:
    """Tách token chữ thường, không dấu — đầu vào cho BM25.

    >>> tokenize("Điều 1, Quyết định!")
    ['dieu', '1', 'quyet', 'dinh']
    >>> tokenize("")
    []
    """
    return _TOKEN_RE.findall(strip_diacritics(normalize_text(text)).lower())


def is_all_caps(text: str) -> bool:
    """True nếu mọi chữ cái đều in hoa (dùng nhận diện tiêu đề chương).

    >>> is_all_caps("CHƯƠNG II - QUY ĐỊNH CHUNG")
    True
    >>> is_all_caps("Chương II")
    False
    >>> is_all_caps("123 -")
    False
    """
    letters = [char for char in text if char.isalpha()]
    return bool(letters) and all(char.isupper() for char in letters)
