"""Route tìm kiếm hybrid."""

from fastapi import APIRouter, Request

from rag_core.api import schemas
from rag_core.api.deps import hit_out, service_of

router = APIRouter(tags=["search"])


@router.post("/v1/search", response_model=schemas.SearchResponse)
def search(body: schemas.SearchRequest, request: Request) -> schemas.SearchResponse:
    hits = service_of(request).search(body.query, body.top_k)
    return schemas.SearchResponse(
        query=body.query, hits=[schemas.HitOut(**hit_out(hit)) for hit in hits]
    )
