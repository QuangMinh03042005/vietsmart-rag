"""Test cấu hình logging và request log."""

import logging
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from rag_core.api.main import create_app
from rag_core.config import Settings
from rag_core.logging import RequestIdFilter, request_id_var, setup_logging
from tests.conftest import FakeEmbedder


def test_setup_logging_is_idempotent() -> None:
    setup_logging("INFO")
    count = len(logging.getLogger().handlers)

    setup_logging("DEBUG")

    assert len(logging.getLogger().handlers) == count


def test_request_id_filter_adds_field() -> None:
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "hi", None, None)
    token = request_id_var.set("abc123")

    assert RequestIdFilter().filter(record) is True
    assert record.__dict__["request_id"] == "abc123"
    request_id_var.reset(token)


def test_request_logging_adds_request_id(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        response = client.get("/health")

    assert response.headers["x-request-id"]
    assert "http GET /health 200" in caplog.text


def test_api_key_is_not_logged(
    settings: Settings, fake_embedder: FakeEmbedder, caplog: pytest.LogCaptureFixture
) -> None:
    secured = replace(settings, api_key="super-secret-key")

    with TestClient(create_app(secured)) as client, caplog.at_level(logging.INFO):
        response = client.post("/v1/search", json={"query": "x"})

    assert response.status_code == 401
    assert "super-secret-key" not in caplog.text
