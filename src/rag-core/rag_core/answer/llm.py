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
_RETRYABLE_STATUS = {408, 429}
_BACKOFF_BASE_S = 0.5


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
    payload: dict[str, object] = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": settings.llm_temperature,
        "stream": stream,
    }
    if settings.llm_max_tokens is not None:
        payload["max_tokens"] = settings.llm_max_tokens
    return payload


def _client(client: httpx.Client | None) -> tuple[httpx.Client, bool]:
    if client is not None:
        return client, False
    return httpx.Client(timeout=get_settings().llm_timeout), True


def _retryable_status(status: int) -> bool:
    return status in _RETRYABLE_STATUS or 500 <= status < 600


def _backoff(stage: str, attempt: int, error: Exception) -> None:
    delay = _BACKOFF_BASE_S * (2**attempt)
    logger.warning(
        "LLM %s lỗi lần %d, thử lại sau %.1fs: %s",
        stage,
        attempt + 1,
        delay,
        error,
    )
    time.sleep(delay)


def _parse_chat(response: httpx.Response) -> str:
    try:
        data = response.json()
        return str(data["choices"][0]["message"]["content"])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LlmError(f"Phản hồi LLM sai định dạng: {response.text[:300]}") from exc


def chat(messages: list[dict[str, str]], *, client: httpx.Client | None = None) -> str:
    """Gọi /chat/completions không stream, retry lỗi tạm thời, trả nội dung message."""
    settings = get_settings()
    retries = max(0, settings.llm_max_retries)
    http, owns = _client(client)
    try:
        for attempt in range(retries + 1):
            started = time.perf_counter()
            try:
                response = http.post(
                    _endpoint(), headers=_headers(), json=_payload(messages, stream=False)
                )
            except httpx.TimeoutException as exc:
                raise LlmError(f"LLM timeout tại {_endpoint()}: {exc}") from exc
            except httpx.HTTPError as exc:
                error = LlmError(f"Không gọi được LLM tại {_endpoint()}: {exc}")
                if attempt < retries:
                    _backoff("chat", attempt, error)
                    continue
                raise error from exc
            logger.info(
                "llm model=%s status=%d %.1fs",
                settings.llm_model,
                response.status_code,
                time.perf_counter() - started,
            )
            if response.status_code < 400:
                return _parse_chat(response)
            error = LlmError(f"LLM trả lỗi {response.status_code}: {response.text[:300]}")
            if _retryable_status(response.status_code) and attempt < retries:
                _backoff("chat", attempt, error)
                continue
            raise error
        raise LlmError("LLM hết số lần thử lại")
    finally:
        if owns:
            http.close()


def stream_chat(
    messages: list[dict[str, str]], *, client: httpx.Client | None = None
) -> Iterator[str]:
    """Gọi /chat/completions với stream=True, retry lỗi trước khi phát delta đầu tiên."""
    settings = get_settings()
    retries = max(0, settings.llm_max_retries)
    http, owns = _client(client)
    try:
        for attempt in range(retries + 1):
            emitted = False
            try:
                with http.stream(
                    "POST", _endpoint(), headers=_headers(), json=_payload(messages, stream=True)
                ) as response:
                    if response.status_code >= 400:
                        error = LlmError(
                            f"LLM trả lỗi {response.status_code}: {response.read()[:300]!r}"
                        )
                        if _retryable_status(response.status_code) and attempt < retries:
                            _backoff("stream", attempt, error)
                            continue
                        raise error
                    for line in response.iter_lines():
                        delta = parse_sse_line(line)
                        if delta:
                            emitted = True
                            yield delta
                    return
            except httpx.TimeoutException as exc:
                raise LlmError(f"LLM timeout tại {_endpoint()}: {exc}") from exc
            except httpx.HTTPError as exc:
                error = LlmError(f"Không gọi được LLM tại {_endpoint()}: {exc}")
                if not emitted and attempt < retries:
                    _backoff("stream", attempt, error)
                    continue
                raise error from exc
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
