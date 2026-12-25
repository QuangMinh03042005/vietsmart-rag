"""Test HTTP API: upload, CRUD, search, chat, auth."""

import io
import time
from dataclasses import replace
from typing import Any

import docx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag_core.answer.rag import Answer
from rag_core.api.main import create_app
from rag_core.chunking.chunker import Chunk
from rag_core.config import Settings
from rag_core.storage.models import NewDocument
from rag_core.storage.store import Store
from tests.conftest import FakeEmbedder


def upload_pdf(client: TestClient, filename: str = "a.pdf") -> Any:
    # TestClient của Starlette trả httpx2.Response trong môi trường này;
    # chỉ dùng .status_code/.json() nên Any là đủ và không phụ thuộc package cụ thể.
    return client.post(
        "/v1/documents",
        files={"file": (filename, b"%PDF-1.4 fake", "application/pdf")},
    )


def test_health_empty_corpus(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "documents": 0,
        "chunks": 0,
        "stale_documents": 0,
    }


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
        files={"file": ("a.xyz", b"hello", "application/octet-stream")},
    )

    assert response.status_code == 415


def test_upload_rejects_oversize(
    settings: Settings, fake_embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(replace(settings, max_upload_mb=0))
    with TestClient(app) as client:
        response = upload_pdf(client)

    assert response.status_code == 413


def test_get_chunks_and_delete(client: TestClient, settings: Settings) -> None:
    body = upload_pdf(client).json()
    document_id = body["document"]["id"]
    sha256 = body["document"]["sha256"]
    assert len(list(settings.pdf_dir.glob("*.pdf"))) == 1
    pages = client.get(f"/v1/documents/{document_id}/pages").json()
    assert pages["total"] == 1
    assert pages["items"][0]["source"] == "text"
    page_dir = settings.pages_dir / sha256
    page_dir.mkdir(parents=True)
    (page_dir / "p0001.png").write_bytes(b"x")

    assert client.get(f"/v1/documents/{document_id}").status_code == 200
    chunks = client.get(f"/v1/documents/{document_id}/chunks").json()
    assert chunks["total"] == 1
    assert chunks["items"][0]["ordinal"] == 0
    assert chunks["items"][0]["verified"] is True
    assert chunks["items"][0]["page_from"] == 1

    assert client.delete(f"/v1/documents/{document_id}").status_code == 204
    assert list(settings.pdf_dir.glob("*.pdf")) == []
    assert not page_dir.exists()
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
    assert "score_rerank" in hits[0]


def test_chat_returns_answer_and_citation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "rag_core.answer.llm.chat", lambda messages: "Theo Điều 1 [1], phạm vi là bảo vệ bí mật."
    )
    upload_pdf(client)

    response = client.post("/v1/chat", json={"question": "phạm vi điều chỉnh?"})

    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["citations"][0]["index"] == 1
    assert "Điều 1" in body["answer"]


def test_chat_refusal_is_serialized(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    refusal = Answer(
        question="q",
        text="Không tìm thấy thông tin trong tài liệu đã nạp.",
        citations=(),
        hits=(),
        refused=True,
        reason="weak_match",
    )
    monkeypatch.setattr("rag_core.answer.rag.answer", lambda *args, **kwargs: refusal)

    response = client.post("/v1/chat", json={"question": "ngoài phạm vi"})

    body = response.json()
    assert body["refused"] is True
    assert body["reason"] == "weak_match"
    assert body["citations"] == []


def test_chat_stream_emits_sse(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "rag_core.answer.llm.stream_chat", lambda messages: iter(["Điều 1.", " [1]"])
    )
    upload_pdf(client)

    with client.stream(
        "POST", "/v1/chat", json={"question": "phạm vi?", "stream": True}
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert '"type": "citations"' in body
    assert '"type": "done"' in body
    assert body.rstrip().endswith("data: [DONE]")


def test_api_key_enforced(settings: Settings, fake_embedder: FakeEmbedder) -> None:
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


def test_health_degraded_when_vectors_stale(
    settings: Settings, fake_embedder: FakeEmbedder
) -> None:
    chunk = Chunk(
        ordinal=0,
        text="nội dung cũ",
        page_from=1,
        page_to=1,
        section_path="Điều 1",
        document="văn bản cũ",
    )
    with Store(settings.db_path) as store:
        store.add_document(
            NewDocument(
                sha256="old",
                filename="old.pdf",
                title="văn bản cũ",
                page_count=1,
                char_count=10,
            ),
            [chunk],
            np.ones((1, 4), dtype=np.float32),
            embedding_model="model-cũ",
        )

    with TestClient(create_app(settings)) as client:
        body = client.get("/health").json()

    assert body["status"] == "degraded"
    assert body["stale_documents"] == 1


def test_chat_uses_precomputed_index(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_answer(question: str, chunks: object, vectors: object, **kwargs: object) -> Answer:
        captured.update(kwargs)
        return Answer(
            question=question, text="x [1]", citations=(), hits=(), refused=False, reason=None
        )

    monkeypatch.setattr("rag_core.answer.rag.answer", fake_answer)
    upload_pdf(client)

    response = client.post("/v1/chat", json={"question": "phạm vi?"})

    assert response.status_code == 200
    assert captured["index"] is not None


def test_upload_background_creates_job(client: TestClient) -> None:
    response = client.post(
        "/v1/documents?background=true",
        files={"file": ("scan.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )

    assert response.status_code == 202
    job_id = response.json()["job"]["id"]
    body: dict[str, Any] = {}
    for _ in range(60):
        body = client.get(f"/v1/jobs/{job_id}").json()
        if body["status"] != "processing":
            break
        time.sleep(0.05)

    assert body["status"] == "done"
    assert client.get(f"/v1/documents/{body['document_id']}").status_code == 200


def test_unknown_job_returns_404(client: TestClient) -> None:
    assert client.get("/v1/jobs/khong-ton-tai").status_code == 404


def test_upload_docx_creates_document(client: TestClient) -> None:
    document = docx.Document()
    document.add_heading("Điều 1. Phạm vi", level=1)
    document.add_paragraph("Nội dung bảo vệ bí mật nhà nước trong đơn vị.")
    buffer = io.BytesIO()
    document.save(buffer)

    response = client.post(
        "/v1/documents",
        files={
            "file": (
                "quy-che.docx",
                buffer.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 201
    assert response.json()["document"]["kind"] == "docx"


def test_ui_root_and_static_assets_are_served(client: TestClient) -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers["content-type"]
    assert "vietsmart-rag" in root.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_ui_assets_remain_public_when_api_key_enabled(settings: Settings) -> None:
    secured = replace(settings, api_key="secret-ui")
    with TestClient(create_app(secured)) as secured_client:
        assert secured_client.get("/").status_code == 200
        assert secured_client.get("/static/app.js").status_code == 200
        assert secured_client.get("/v1/stats").status_code == 401
        assert (
            secured_client.get("/v1/stats", headers={"X-API-Key": "secret-ui"}).status_code == 200
        )


def test_chat_non_stream_includes_citation_verified(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag_core.answer.rag import Citation

    answer_with_scan = Answer(
        question="phạm vi?",
        text="Theo [1] và [2].",
        citations=(
            Citation(1, "Văn bản text", "Điều 1", 1, 1, "đoạn 1", verified=True),
            Citation(2, "Bản scan", "Điều 2", 2, 2, "đoạn 2", verified=False),
        ),
        hits=(),
        refused=False,
        reason=None,
    )
    monkeypatch.setattr("rag_core.answer.rag.answer", lambda *args, **kwargs: answer_with_scan)

    response = client.post("/v1/chat", json={"question": "phạm vi?", "stream": False})

    assert response.status_code == 200
    citations = response.json()["citations"]
    assert [c["verified"] for c in citations] == [True, False]


def test_list_tags_and_search_with_tag_filter(client: TestClient) -> None:
    upload_pdf(client)
    tags_res = client.get("/v1/tags")
    assert tags_res.status_code == 200
    body = tags_res.json()
    assert len(body["tags"]) == 14
    assert body["total_chunks"] == 1
    assert body["tagged_chunks"] == 0

    filtered = client.post(
        "/v1/search",
        json={"query": "bí mật", "top_k": 5, "tags": ["che_tai_xu_phat"], "tag_mode": "any"},
    )
    assert filtered.status_code == 200
    assert filtered.json()["hits"] == []

    retag_res = client.post("/v1/tags/retag")
    assert retag_res.status_code == 503


def test_search_and_chat_accept_document_ids_and_history(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    uploaded = upload_pdf(client)
    doc_id = uploaded.json()["document"]["id"]

    hit_res = client.post(
        "/v1/search", json={"query": "bí mật", "top_k": 5, "document_ids": [doc_id]}
    )
    assert hit_res.status_code == 200
    assert len(hit_res.json()["hits"]) == 1
    assert hit_res.json()["hits"][0]["document_id"] == doc_id

    miss_res = client.post(
        "/v1/search", json={"query": "bí mật", "top_k": 5, "document_ids": ["khong-co"]}
    )
    assert miss_res.status_code == 200
    assert miss_res.json()["hits"] == []

    captured: dict[str, Any] = {}

    def fake_answer(question: str, chunks: object, vectors: object, **kwargs: object) -> Answer:
        captured.update(kwargs)
        return Answer(
            question=question,
            text="Theo Điều 1 [1].",
            citations=(),
            hits=(),
            refused=False,
            reason=None,
            rewritten_question="Câu hỏi độc lập",
        )

    monkeypatch.setattr("rag_core.answer.rag.answer", fake_answer)
    chat_res = client.post(
        "/v1/chat",
        json={
            "question": "Còn hành vi bị cấm?",
            "document_ids": [doc_id],
            "history": [{"role": "user", "content": "Phạm vi điều chỉnh?"}],
        },
    )
    assert chat_res.status_code == 200
    assert chat_res.json()["rewritten_question"] == "Câu hỏi độc lập"
    assert captured["document_ids"] == [doc_id]
    assert len(captured["history"]) == 1
