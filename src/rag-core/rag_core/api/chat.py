"""Route hỏi đáp (thường và stream SSE)."""

from collections.abc import Iterator
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from rag_core.answer import rag
from rag_core.api import schemas
from rag_core.api.deps import service_of, sse
from rag_core.api.service import Corpus

router = APIRouter(tags=["chat"])


def _stream_answer(
    corpus: Corpus, question: str, top_k: int, tags: list[str], tag_mode: str
) -> Iterator[str]:
    for event in rag.answer_stream(
        question,
        corpus.chunks,
        corpus.vectors,
        top_k=top_k,
        index=corpus.index,
        tags=tags,
        tag_mode=tag_mode,
    ):
        yield sse(event)
    yield "data: [DONE]\n\n"


@router.post("/v1/chat")
def chat(body: schemas.ChatRequest, request: Request) -> Any:
    corpus = service_of(request).snapshot()
    if body.stream:
        return StreamingResponse(
            _stream_answer(corpus, body.question, body.top_k, body.tags, body.tag_mode),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
        )
    result = rag.answer(
        body.question,
        corpus.chunks,
        corpus.vectors,
        top_k=body.top_k,
        index=corpus.index,
        tags=body.tags,
        tag_mode=body.tag_mode,
    )
    return schemas.ChatResponse(
        question=result.question,
        answer=result.text,
        citations=[schemas.CitationOut(**asdict(citation)) for citation in result.citations],
        refused=result.refused,
        reason=result.reason,
    )
