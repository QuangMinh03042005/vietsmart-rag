"""Test client LLM bằng httpx.MockTransport: không gọi mạng."""

import json
from collections.abc import Callable
from dataclasses import replace

import httpx
import pytest

from rag_core.answer import llm
from rag_core.config import get_settings


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _ok_handler(request: httpx.Request) -> httpx.Response:
    assert request.url.path.endswith("/chat/completions")
    body = json.loads(request.content)
    assert body["model"]
    assert body["stream"] is False
    return httpx.Response(200, json={"choices": [{"message": {"content": "Điều 16 [1]"}}]})


def test_chat_returns_message_content() -> None:
    with _client(_ok_handler) as client:
        assert llm.chat([{"role": "user", "content": "?"}], client=client) == "Điều 16 [1]"


def test_chat_raises_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with _client(handler) as client, pytest.raises(llm.LlmError, match="500"):
        llm.chat([], client=client)


def test_chat_raises_on_bad_payload() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    with _client(handler) as client, pytest.raises(llm.LlmError, match="sai định dạng"):
        llm.chat([], client=client)


def test_stream_parses_sse_deltas() -> None:
    body = "".join(
        [
            'data: {"choices":[{"delta":{"content":"Điều "}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"16"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    with _client(handler) as client:
        assert list(llm.stream_chat([], client=client)) == ["Điều ", "16"]


def test_stream_raises_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    with _client(handler) as client, pytest.raises(llm.LlmError, match="503"):
        list(llm.stream_chat([], client=client))


def test_parse_sse_line_ignores_non_data() -> None:
    assert llm.parse_sse_line("") == ""
    assert llm.parse_sse_line("event: ping") == ""
    assert llm.parse_sse_line("data: [DONE]") == ""
    assert llm.parse_sse_line("data: not-json") == ""


def test_chat_retries_transient_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rag_core.answer.llm.time.sleep", lambda seconds: None)
    monkeypatch.setattr(
        "rag_core.answer.llm.get_settings", lambda: replace(get_settings(), llm_max_retries=2)
    )

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, text="down")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    with _client(handler) as client:
        assert llm.chat([], client=client) == "ok"
    assert attempts == 3


def test_chat_does_not_retry_client_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rag_core.answer.llm.time.sleep", lambda seconds: None)
    monkeypatch.setattr(
        "rag_core.answer.llm.get_settings", lambda: replace(get_settings(), llm_max_retries=2)
    )

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, text="bad request")

    with _client(handler) as client, pytest.raises(llm.LlmError, match="400"):
        llm.chat([], client=client)
    assert attempts == 1


def test_stream_retries_before_first_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rag_core.answer.llm.time.sleep", lambda seconds: None)
    monkeypatch.setattr(
        "rag_core.answer.llm.get_settings", lambda: replace(get_settings(), llm_max_retries=2)
    )

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="down")
        body = 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    with _client(handler) as client:
        assert list(llm.stream_chat([], client=client)) == ["ok"]
    assert attempts == 2


def test_chat_does_not_retry_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rag_core.answer.llm.time.sleep", lambda seconds: None)
    monkeypatch.setattr(
        "rag_core.answer.llm.get_settings",
        lambda: replace(get_settings(), llm_max_retries=2, llm_max_tokens=None),
    )

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("quá hạn", request=request)

    with _client(handler) as client, pytest.raises(llm.LlmError, match="timeout"):
        llm.chat([], client=client)
    assert attempts == 1


def test_payload_includes_max_tokens_only_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    with _client(handler) as client:
        monkeypatch.setattr(
            "rag_core.answer.llm.get_settings",
            lambda: replace(get_settings(), llm_max_retries=0, llm_max_tokens=512),
        )
        llm.chat([], client=client)
        monkeypatch.setattr(
            "rag_core.answer.llm.get_settings",
            lambda: replace(get_settings(), llm_max_retries=0, llm_max_tokens=None),
        )
        llm.chat([], client=client)
    assert bodies[0]["max_tokens"] == 512
    assert "max_tokens" not in bodies[1]
