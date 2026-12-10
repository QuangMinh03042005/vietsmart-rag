"""FastAPI cho rag-core.

Chạy: rag-core-api  hoặc  uvicorn rag_core.main:app --port 8001
Chi tiết endpoint: docs/rag-core/api.md
"""

import hashlib
import json
import logging
import threading
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from rag_core import rag, schemas
from rag_core.chunker import Chunk
from rag_core.config import Settings, get_settings
from rag_core.index import ChunkIndex, SearchHit
from rag_core.ingest import IngestResult, ingest_file
from rag_core.pdf import PdfTextError
from rag_core.store import DocumentRow, Store

logger = logging.getLogger(__name__)

SNIPPET_CHARS = 200
PUBLIC_PATHS = {"/health", "/docs", "/redoc", "/openapi.json"}


class Service:
    """Store + corpus trong RAM, reload sau ingest/delete."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = Store(settings.db_path)
        self._chunks: list[Chunk] = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._index: ChunkIndex | None = None
        self._lock = threading.Lock()
        self.reload()

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    @property
    def vectors(self) -> np.ndarray:
        return self._vectors

    def close(self) -> None:
        self.store.close()

    def reload(self) -> None:
        chunks, vectors = self.store.load_corpus()
        index = ChunkIndex(chunks, vectors) if chunks else None
        with self._lock:
            self._chunks = chunks
            self._vectors = vectors
            self._index = index

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        if self._index is None:
            return []
        from rag_core.embedder import get_embedder

        vector = get_embedder().embed([query])[0]
        return self._index.search(query, vector, top_k=top_k)

    def ingest(self, path: Path, *, title: str | None) -> IngestResult:
        result = ingest_file(self.store, self.settings, path, title=title)
        self.reload()
        return result


def _document_out(row: DocumentRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "sha256": row.sha256,
        "filename": row.filename,
        "title": row.title,
        "page_count": row.page_count,
        "char_count": row.char_count,
        "chunk_count": row.chunk_count,
        "pipeline_version": row.pipeline_version,
        "embedding_model": row.embedding_model,
        "embedding_dim": row.embedding_dim,
        "status": row.status,
        "metadata": json.loads(row.metadata_json or "{}"),
        "created_at": row.created_at,
    }


def _hit_out(hit: SearchHit) -> dict[str, Any]:
    chunk = hit.chunk
    return {
        "rank": hit.rank,
        "score_fused": round(hit.score_fused, 6),
        "score_dense": round(hit.score_dense, 4),
        "score_bm25": round(hit.score_bm25, 4),
        "weak_match": hit.weak_match,
        "document": chunk.document,
        "document_id": chunk.document_id,
        "section_path": chunk.section_path,
        "page_from": chunk.page_from,
        "page_to": chunk.page_to,
        "snippet": chunk.text.replace("\n", " ")[:SNIPPET_CHARS],
    }


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=_json_default)}\n\n"


def _json_default(value: object) -> object:
    return asdict(value) if hasattr(value, "__dataclass_fields__") else str(value)


def _stream_answer(service: Service, question: str, top_k: int) -> Iterator[str]:
    chunks = list(service.chunks)
    vectors = service.vectors
    for event in rag.answer_stream(question, chunks, vectors, top_k=top_k):
        yield _sse(event)
    yield "data: [DONE]\n\n"


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> Iterator[None]:
        service = Service(resolved)
        application.state.service = service
        logger.info("rag-core sẵn sàng: %d chunk", len(service.chunks))
        try:
            yield
        finally:
            service.close()

    application = FastAPI(
        title="rag-core",
        version="0.1.0",
        description="Tra cứu tài liệu PDF text tiếng Việt: hybrid search + trả lời có trích dẫn.",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def require_api_key(request: Request, call_next: Any) -> Any:
        needs_key = resolved.api_key and request.url.path not in PUBLIC_PATHS
        if needs_key and request.headers.get("x-api-key") != resolved.api_key:
            return JSONResponse({"detail": "API key không hợp lệ"}, status_code=401)
        return await call_next(request)

    def service_of(request: Request) -> Service:
        return request.app.state.service  # type: ignore[no-any-return]

    @application.get("/health")
    def health(request: Request) -> dict[str, Any]:
        store_stats = service_of(request).store.stats()
        return {"status": "ok", "documents": store_stats.documents, "chunks": store_stats.chunks}

    @application.get("/v1/stats", response_model=schemas.StatsOut)
    def stats(request: Request) -> schemas.StatsOut:
        service = service_of(request)
        store_stats = service.store.stats()
        return schemas.StatsOut(
            documents=store_stats.documents,
            chunks=store_stats.chunks,
            embedding_model=store_stats.embedding_model,
            embedding_dim=store_stats.embedding_dim,
            db_bytes=store_stats.db_bytes,
            llm_model=service.settings.llm_model,
            corpus_loaded=bool(service.chunks),
        )

    @application.post("/v1/documents", response_model=schemas.UploadOut)
    def upload_document(
        request: Request,
        response: Response,
        file: UploadFile = File(...),
        title: str | None = Query(default=None, max_length=300),
    ) -> dict[str, Any]:
        service = service_of(request)
        data = file.file.read()
        limit = service.settings.max_upload_mb * 1024 * 1024
        if len(data) > limit:
            raise HTTPException(413, f"File vượt quá {service.settings.max_upload_mb} MB")
        if not data.startswith(b"%PDF"):
            raise HTTPException(415, "Chỉ hỗ trợ PDF")
        sha256 = hashlib.sha256(data).hexdigest()
        target = service.settings.pdf_dir / f"{sha256}.pdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        try:
            result = service.ingest(target, title=title or Path(file.filename or "tai-lieu").stem)
        except PdfTextError as exc:
            raise HTTPException(422, str(exc)) from exc
        row = service.store.get_document(result.document_id)
        if row is None:
            raise HTTPException(500, "Không đọc lại được tài liệu vừa ghi")
        response.status_code = 200 if result.deduped else 201
        return {"document": _document_out(row), "deduped": result.deduped}

    @application.get("/v1/documents", response_model=schemas.DocumentListOut)
    def list_documents(
        request: Request,
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> schemas.DocumentListOut:
        rows = service_of(request).store.list_documents()
        page = rows[offset : offset + limit]
        return schemas.DocumentListOut(
            total=len(rows), items=[schemas.DocumentOut(**_document_out(row)) for row in page]
        )

    @application.get("/v1/documents/{document_id}", response_model=schemas.DocumentOut)
    def get_document(request: Request, document_id: str) -> schemas.DocumentOut:
        row = service_of(request).store.get_document(document_id)
        if row is None:
            raise HTTPException(404, "Không tìm thấy tài liệu")
        return schemas.DocumentOut(**_document_out(row))

    @application.get("/v1/documents/{document_id}/chunks", response_model=schemas.ChunkListOut)
    def list_chunks(
        request: Request,
        document_id: str,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> schemas.ChunkListOut:
        service = service_of(request)
        if service.store.get_document(document_id) is None:
            raise HTTPException(404, "Không tìm thấy tài liệu")
        chunks = service.store.list_chunks(document_id, limit=limit, offset=offset)
        items = [
            schemas.ChunkOut(
                ordinal=chunk.ordinal,
                text=chunk.text,
                section_path=chunk.section_path,
                page_from=chunk.page_from,
                page_to=chunk.page_to,
                char_count=len(chunk.text),
            )
            for chunk in chunks
        ]
        return schemas.ChunkListOut(total=len(items), items=items)

    @application.delete("/v1/documents/{document_id}", status_code=204)
    def delete_document(request: Request, document_id: str) -> Response:
        service = service_of(request)
        if not service.store.delete_document(document_id):
            raise HTTPException(404, "Không tìm thấy tài liệu")
        service.reload()
        return Response(status_code=204)

    @application.post("/v1/search", response_model=schemas.SearchResponse)
    def search(body: schemas.SearchRequest, request: Request) -> schemas.SearchResponse:
        hits = service_of(request).search(body.query, body.top_k)
        return schemas.SearchResponse(
            query=body.query, hits=[schemas.HitOut(**_hit_out(hit)) for hit in hits]
        )

    @application.post("/v1/chat")
    def chat(body: schemas.ChatRequest, request: Request) -> Any:
        service = service_of(request)
        if body.stream:
            return StreamingResponse(
                _stream_answer(service, body.question, body.top_k),
                media_type="text/event-stream",
                headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
            )
        result = rag.answer(body.question, service.chunks, service.vectors, top_k=body.top_k)
        return schemas.ChatResponse(
            question=result.question,
            answer=result.text,
            citations=[schemas.CitationOut(**asdict(citation)) for citation in result.citations],
            refused=result.refused,
            reason=result.reason,
        )

    return application


app = create_app()


def run() -> None:
    """Console script rag-core-api."""
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001)
