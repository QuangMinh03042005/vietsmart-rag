"""Test HTTP API: upload, CRUD, search, chat, auth."""

from dataclasses import replace

from fastapi.testclient import TestClient

from rag_core.config import Settings
from rag_core.main import create_app
from rag_core.rag import Answer


def upload_pdf(client: TestClient, filename: str = "a.pdf") -> object:
    return client.post(
        "/v1/documents",
        files={"file": (filename, b"%PDF-1.4 fake", "application/pdf")},
    )


def test_health_empty_corpus(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "documents": 0, "chunks": 0}


def test_upload_creates_document(client: TestClient) -> None:
    response = upload_pdf(client)

    assert response.status_code == 201
    body = response.json()
    assert body["deduped"] is False
    assert body["document"]["title"] == "a"
    assert body["document"]["chunk_count"] == 1
    assert client.get("/v1/documents").json()["total"] == 1


def test_upload_same_bytes_is_deduped(client: TestClient) -> None:
    upload_pdf(client)

    response = upload_pdf(client)

    assert response.status_code == 200
    assert response.json()["deduped"] is True
    assert client.get("/v1/documents").json()["total"] == 1


def test_upload_rejects_non_pdf(client: TestClient) -> None:
    response = client.post(
        "/v1/documents",
        files={"file": ("a.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 415


def test_upload_rejects_oversize(
    settings: Settings, fake_embedder: object, monkeypatch: object
) -> None:
    app = create_app(replace(settings, max_upload_mb=0))
    with TestClient(app) as client:
        response = upload_pdf(client)

    assert response.status_code == 413


def test_get_chunks_and_delete(client: TestClient) -> None:
    document_id = upload_pdf(client).json()["document"]["id"]

    assert client.get(f"/v1/documents/{document_id}").status_code == 200
    chunks = client.get(f"/v1/documents/{document_id}/chunks").json()
    assert chunks["items"][0]["ordinal"] == 0
    assert chunks["items"][0]["page_from"] == 1

    assert client.delete(f"/v1/documents/{document_id}").status_code == 204
    assert client.get(f"/v1/documents/{document_id}").status_code == 404
    assert client.get("/v1/documents").json()["total"] == 0


def test_search_returns_hits(client: TestClient) -> None:
    upload_pdf(client)

    response = client.post("/v1/search", json={"query": "bảo vệ bí mật", "top_k": 3})

    assert response.status_code == 200
    hits = response.json()["hits"]
    assert hits
    assert hits[0]["document"] == "a"
    assert hits[0]["section_path"].startswith("Điều 1")


def test_chat_returns_answer_and_citation(client: TestClient, monkeypatch: object) -> None:
    monkeypatch.setattr(
        "rag_core.llm.chat", lambda messages: "Theo Điều 1 [1], phạm vi là bảo vệ bí mật."
    )
    upload_pdf(client)

    response = client.post("/v1/chat", json={"question": "phạm vi điều chỉnh?"})

    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["citations"][0]["index"] == 1
    assert "Điều 1" in body["answer"]


def test_chat_refusal_is_serialized(client: TestClient, monkeypatch: object) -> None:
    refusal = Answer(
        question="q",
        text="Không tìm thấy thông tin trong tài liệu đã nạp.",
        citations=(),
        hits=(),
        refused=True,
        reason="weak_match",
    )
    monkeypatch.setattr("rag_core.main.rag.answer", lambda *args, **kwargs: refusal)

    response = client.post("/v1/chat", json={"question": "ngoài phạm vi"})

    body = response.json()
    assert body["refused"] is True
    assert body["reason"] == "weak_match"
    assert body["citations"] == []


def test_chat_stream_emits_sse(client: TestClient, monkeypatch: object) -> None:
    monkeypatch.setattr("rag_core.llm.stream_chat", lambda messages: iter(["Điều 1.", " [1]"]))
    upload_pdf(client)

    with client.stream(
        "POST", "/v1/chat", json={"question": "phạm vi?", "stream": True}
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert '"type": "citations"' in body
    assert '"type": "done"' in body
    assert body.rstrip().endswith("data: [DONE]")


def test_api_key_enforced(settings: Settings, fake_embedder: object) -> None:
    app = create_app(replace(settings, api_key="secret"))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/v1/search", json={"query": "x"}).status_code == 401
        allowed = client.post("/v1/search", json={"query": "x"}, headers={"X-API-Key": "secret"})

    assert allowed.status_code == 200


def test_stats(client: TestClient) -> None:
    upload_pdf(client)

    body = client.get("/v1/stats").json()

    assert body["documents"] == 1
    assert body["chunks"] == 1
    assert body["corpus_loaded"] is True
