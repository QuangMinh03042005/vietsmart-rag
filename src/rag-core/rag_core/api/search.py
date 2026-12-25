"""Route tìm kiếm hybrid và thống kê/backfill nhãn chunk."""

from collections import Counter

from fastapi import APIRouter, HTTPException, Query, Request

from rag_core.api import schemas
from rag_core.api.deps import hit_out, service_of
from rag_core.search.tagger import DEFAULT_TAXONOMY, TAXONOMY_BY_ID, TaggerError, get_tagger
from rag_core.storage.retag import retag_store

router = APIRouter(tags=["search"])


@router.post("/v1/search", response_model=schemas.SearchResponse)
def search(body: schemas.SearchRequest, request: Request) -> schemas.SearchResponse:
    hits = service_of(request).search(
        body.query,
        body.top_k,
        tags=body.tags,
        tag_mode=body.tag_mode,
        document_ids=body.document_ids,
    )
    return schemas.SearchResponse(
        query=body.query, hits=[schemas.HitOut(**hit_out(hit)) for hit in hits]
    )


@router.get("/v1/tags", response_model=schemas.TagsResponse)
def list_tags(request: Request) -> schemas.TagsResponse:
    service = service_of(request)
    corpus = service.snapshot()
    counts: Counter[str] = Counter()
    tagged_chunks = 0
    for chunk in corpus.chunks:
        if chunk.tags:
            tagged_chunks += 1
            counts.update(chunk.tags)
    items = [
        schemas.TagCountOut(
            id=spec.id, group=spec.group, name_vi=spec.name_vi, count=counts.get(spec.id, 0)
        )
        for spec in DEFAULT_TAXONOMY
    ]
    # Giữ cả nhãn mới nếu tagger-api mở rộng taxonomy vượt quá bản mặc định.
    for tag_id in sorted(counts):
        if tag_id not in TAXONOMY_BY_ID:
            items.append(
                schemas.TagCountOut(id=tag_id, group="other", name_vi=tag_id, count=counts[tag_id])
            )
    return schemas.TagsResponse(
        tags=items,
        total_chunks=len(corpus.chunks),
        tagged_chunks=tagged_chunks,
        tagger_enabled=bool(service.settings.tagger_url),
    )


@router.post("/v1/tags/retag", response_model=schemas.RetagResponse)
def retag_corpus(
    request: Request,
    only_untagged: bool = Query(default=False),
) -> schemas.RetagResponse:
    service = service_of(request)
    tagger = get_tagger(service.settings)
    if tagger is None:
        raise HTTPException(503, "Chưa cấu hình RAGCORE_TAGGER_URL")
    try:
        stats = retag_store(
            service.store,
            tagger,
            batch_size=service.settings.tagger_batch_size,
            only_untagged=only_untagged,
        )
    except TaggerError as exc:
        raise HTTPException(502, str(exc)) from exc
    service.reload()
    return schemas.RetagResponse(
        total_chunks=stats.total_chunks,
        updated_chunks=stats.updated_chunks,
        tagged_chunks=stats.tagged_chunks,
        elapsed_s=stats.elapsed_s,
    )
