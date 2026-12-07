"""Chuẩn hoá văn bản tiếng Việt: NFC, bỏ dấu, tokenize.

Mọi hàm ở đây đều thuần (không I/O) để test và tái sử dụng dễ dàng.
"""

import re
import unicodedata

_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\ufeff"), None)
_SPACES_RE = re.compile(r"[ \t\u00a0]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    """Đưa văn bản về NFC, bỏ ký tự vô hình, gọn khoảng trắng."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_INVISIBLE)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANK_LINES_RE.sub("\n\n", text).strip()


def strip_diacritics(text: str) -> str:
    """Bỏ dấu tiếng Việt: "Quyết định" -> "Quyet dinh" (đ/Đ không phải dấu tổ hợp)."""
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return without_marks.replace("đ", "d").replace("Đ", "D")


def tokenize(text: str) -> list[str]:
    """Tách token chữ thường, không dấu — đầu vào cho BM25."""
    return _TOKEN_RE.findall(strip_diacritics(normalize_text(text)).lower())


def is_all_caps(text: str) -> bool:
    """True nếu mọi chữ cái đều in hoa (dùng nhận diện tiêu đề chương)."""
    letters = [char for char in text if char.isalpha()]
    return bool(letters) and all(char.isupper() for char in letters)
