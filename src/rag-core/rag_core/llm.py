"""Client OpenAI-compatible tối giản bằng httpx: chat và SSE.

Chi tiết: docs/rag-core/answer.md
"""

import json
import logging
import time
from collections.abc import Iterator

import httpx

from rag_core.config import get_settings

logger = logging.getLogger(__name__)

_DONE = "[DONE]"


class LlmError(RuntimeError):
    """Không gọi được LLM hoặc phản hồi sai định dạng."""


def _endpoint() -> str:
    return f"{get_settings().llm_base_url.rstrip('/')}/chat/completions"


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    token = get_settings().llm_api_key
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _payload(messages: list[dict[str, str]], *, stream: bool) -> dict[str, object]:
    settings = get_settings()
    return {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": settings.llm_temperature,
        "stream": stream,
    }


def _client(client: httpx.Client | None) -> tuple[httpx.Client, bool]:
    if client is not None:
        return client, False
    return httpx.Client(timeout=get_settings().llm_timeout), True


def chat(messages: list[dict[str, str]], *, client: httpx.Client | None = None) -> str:
    """Gọi /chat/completions không stream, trả nội dung message."""
    settings = get_settings()
    http, owns = _client(client)
    started = time.perf_counter()
    try:
        response = http.post(_endpoint(), headers=_headers(), json=_payload(messages, stream=False))
    except httpx.HTTPError as exc:
        raise LlmError(f"Không gọi được LLM tại {_endpoint()}: {exc}") from exc
    finally:
        if owns:
            http.close()
    logger.info(
        "llm model=%s status=%d %.1fs",
        settings.llm_model,
        response.status_code,
        time.perf_counter() - started,
    )
    if response.status_code >= 400:
        raise LlmError(f"LLM trả lỗi {response.status_code}: {response.text[:300]}")
    try:
        data = response.json()
        return str(data["choices"][0]["message"]["content"])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LlmError(f"Phản hồi LLM sai định dạng: {response.text[:300]}") from exc


def stream_chat(
    messages: list[dict[str, str]], *, client: httpx.Client | None = None
) -> Iterator[str]:
    """Gọi /chat/completions với stream=True, yield từng delta text."""
    http, owns = _client(client)
    try:
        with http.stream(
            "POST", _endpoint(), headers=_headers(), json=_payload(messages, stream=True)
        ) as response:
            if response.status_code >= 400:
                raise LlmError(f"LLM trả lỗi {response.status_code}: {response.read()[:300]!r}")
            for line in response.iter_lines():
                delta = parse_sse_line(line)
                if delta:
                    yield delta
    except httpx.HTTPError as exc:
        raise LlmError(f"Không gọi được LLM tại {_endpoint()}: {exc}") from exc
    finally:
        if owns:
            http.close()


def parse_sse_line(line: str) -> str:
    """Tách delta text từ một dòng SSE; trả chuỗi rỗng nếu không phải dữ liệu."""
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return ""
    payload = stripped[len("data:") :].strip()
    if not payload or payload == _DONE:
        return ""
    try:
        data = json.loads(payload)
        return str(data["choices"][0]["delta"].get("content") or "")
    except (ValueError, KeyError, IndexError, TypeError):
        return ""
