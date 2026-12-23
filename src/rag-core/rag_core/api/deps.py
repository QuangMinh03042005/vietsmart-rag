"""Helper dùng chung cho router: Service, serialize, SSE."""

import json
from typing import Any, cast

from fastapi import Request

from rag_core.api.service import Service
from rag_core.search.index import SearchHit
from rag_core.storage.models import DocumentRow

SNIPPET_CHARS = 200


def service_of(request: Request) -> Service:
    return cast(Service, request.app.state.service)


def document_out(row: DocumentRow) -> dict[str, Any]:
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
        "kind": row.kind,
        "ocr_engine": row.ocr_engine,
        "scan_pages": row.scan_pages,
        "metadata": json.loads(row.metadata_json or "{}"),
        "created_at": row.created_at,
    }


def hit_out(hit: SearchHit) -> dict[str, Any]:
    chunk = hit.chunk
    return {
        "rank": hit.rank,
        "score_fused": round(hit.score_fused, 6),
        "score_dense": round(hit.score_dense, 4),
        "score_bm25": round(hit.score_bm25, 4),
        "score_rerank": (round(hit.score_rerank, 4) if hit.score_rerank is not None else None),
        "weak_match": hit.weak_match,
        "document": chunk.document,
        "document_id": chunk.document_id,
        "section_path": chunk.section_path,
        "page_from": chunk.page_from,
        "page_to": chunk.page_to,
        "snippet": chunk.text.replace("\n", " ")[:SNIPPET_CHARS],
        "verified": chunk.verified,
        "tags": list(chunk.tags),
    }


def sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=_json_default)}\n\n"


def _json_default(value: object) -> object:
    fields = getattr(value, "__dataclass_fields__", None)
    if isinstance(fields, dict):
        return {name: getattr(value, name) for name in fields}
    return str(value)
