"""Đọc email .eml: lấy phần text/plain."""

import email
import logging
from email.header import decode_header
from email.message import Message
from pathlib import Path

from rag_core.errors import DocumentError
from rag_core.readers.base import PageText
from rag_core.text import normalize_text

logger = logging.getLogger(__name__)


def _body_text(message: Message) -> str:
    if not message.is_multipart():
        payload = message.get_payload(decode=True)
        if isinstance(payload, bytes):
            charset = message.get_content_charset() or "utf-8"
            return payload.decode(charset, errors="replace")
        return str(message.get_payload())
    parts: list[str] = []
    for part in message.walk():
        if part.get_content_type() == "text/plain":
            payload = part.get_payload(decode=True)
            if isinstance(payload, bytes):
                charset = part.get_content_charset() or "utf-8"
                parts.append(payload.decode(charset, errors="replace"))
    return "\n\n".join(parts)


def read_eml_pages(path: Path) -> list[PageText]:
    if not path.is_file():
        raise DocumentError(f"Không tìm thấy file EML: {path}")
    try:
        message = email.message_from_bytes(path.read_bytes())
    except Exception as exc:
        raise DocumentError(f"Không đọc được {path.name}: {exc}") from exc
    body = normalize_text(_body_text(message))
    if len(body) < 20:
        raise DocumentError(f"{path.name} không có nội dung text")
    raw_subject = str(message.get("Subject", path.stem))
    subject = "".join(
        part.decode(charset or "utf-8", errors="replace") if isinstance(part, bytes) else part
        for part, charset in decode_header(raw_subject)
    )
    header = f"# {subject}"
    logger.info("eml chars=%d", len(body))
    return [PageText(page_no=1, markdown=f"{header}\n\n{body}", source="eml")]
