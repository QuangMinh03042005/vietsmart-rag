"""Route sức khoẻ và thống kê."""

from typing import Any

from fastapi import APIRouter, Request

from rag_core.api import schemas
from rag_core.api.deps import service_of

router = APIRouter()


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    service = service_of(request)
    stale = len(service.stale_documents)
    return {
        "status": "degraded" if stale else "ok",
        "documents": service.stats.documents,
        "chunks": service.stats.chunks,
        "stale_documents": stale,
    }


@router.get("/v1/stats", response_model=schemas.StatsOut)
def stats(request: Request) -> schemas.StatsOut:
    service = service_of(request)
    store_stats = service.stats
    return schemas.StatsOut(
        documents=store_stats.documents,
        chunks=store_stats.chunks,
        embedding_model=store_stats.embedding_model,
        embedding_dim=store_stats.embedding_dim,
        db_bytes=store_stats.db_bytes,
        llm_model=service.settings.llm_model,
        corpus_loaded=bool(service.snapshot().chunks),
        stale_documents=len(service.stale_documents),
    )
