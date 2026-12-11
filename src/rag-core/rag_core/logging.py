"""Cấu hình logging cho CLI và API.

Chi tiết: docs/rag-core/logging.md
"""

import json
import logging
import sys
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_TEXT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s req=%(request_id)s %(message)s"
_NOISY = ("httpx", "httpcore", "urllib3", "sentence_transformers")
_QUIET = ("huggingface_hub",)


class NoisyFilter(logging.Filter):
    """Chặn warning ồn ào của thư viện (HF warning xuất hiện cả khi đã set level)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.levelno < logging.ERROR and record.name.startswith(_QUIET))


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get("-")
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _handler(stream: Any, formatter: logging.Formatter) -> logging.Handler:
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter)
    handler.addFilter(RequestIdFilter())
    handler.addFilter(NoisyFilter())
    return handler


def setup_logging(level: str = "INFO", *, json_mode: bool = False, log_file: str = "") -> None:
    """Gắn handler stderr + file xoay vòng (tuỳ chọn); gọi nhiều lần không nhân handler."""
    root = logging.getLogger()
    if getattr(root, "_ragcore_configured", False):
        return
    formatter: logging.Formatter = (
        JsonFormatter() if json_mode else logging.Formatter(_TEXT_FORMAT, "%Y-%m-%d %H:%M:%S")
    )
    root.addHandler(_handler(sys.stderr, formatter))
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            path, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(RequestIdFilter())
        file_handler.addFilter(NoisyFilter())
        root.addHandler(file_handler)
    root.setLevel(level.upper())
    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)
    for name in _QUIET:
        logging.getLogger(name).setLevel(logging.ERROR)
    root._ragcore_configured = True  # type: ignore[attr-defined]
