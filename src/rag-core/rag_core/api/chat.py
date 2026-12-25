"""Route hỏi đáp (thường và stream SSE)."""

from collections.abc import Iterator
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from rag_core.answer import rag
from rag_core.answer.history import HistoryTurn
from rag_core.api import schemas
from rag_core.api.deps import service_of, sse
from rag_core.api.service import Corpus

router = APIRouter(tags=["chat"])


def _stream_answer(
    corpus: Corpus,
    question: str,
    top_k: int,
    tags: list[str],
    tag_mode: str,
    document_ids: list[str],
    history: tuple[HistoryTurn, ...],
) -> Iterator[str]:
    for event in rag.answer_stream(
        question,
        corpus.chunks,
        corpus.vectors,
        top_k=top_k,
        index=corpus.index,
        tags=tags,
        tag_mode=tag_mode,
        document_ids=document_ids,
        history=history,
    ):
        yield sse(event)
    yield "data: [DONE]\n\n"


@router.post("/v1/chat")
def chat(body: schemas.ChatRequest, request: Request) -> Any:
    corpus = service_of(request).snapshot()
    history = tuple(HistoryTurn(role=turn.role, content=turn.content) for turn in body.history)
    if body.stream:
        return StreamingResponse(
            _stream_answer(
                corpus,
                body.question,
                body.top_k,
                body.tags,
                body.tag_mode,
                body.document_ids,
                history,
            ),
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
        document_ids=body.document_ids,
        history=history,
    )
    return schemas.ChatResponse(
        question=result.question,
        answer=result.text,
        citations=[schemas.CitationOut(**asdict(citation)) for citation in result.citations],
        refused=result.refused,
        reason=result.reason,
        rewritten_question=result.rewritten_question,
    )
