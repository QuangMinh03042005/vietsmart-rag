"""Retrieve → prompt → LLM → câu trả lời kèm trích dẫn.

Chi tiết: docs/rag-core/answer.md
"""

import logging
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from rag_core.answer import llm
from rag_core.answer.history import HistoryTurn, rewrite_query
from rag_core.answer.prompt import (
    MAX_CITATION_INDEX as MAX_CITATION_INDEX,
)
from rag_core.answer.prompt import (
    REFUSAL_MARKER as REFUSAL_MARKER,
)
from rag_core.answer.prompt import (
    SNIPPET_CHARS as SNIPPET_CHARS,
)
from rag_core.answer.prompt import (
    SYSTEM_PROMPT as SYSTEM_PROMPT,
)
from rag_core.answer.prompt import (
    Citation as Citation,
)
from rag_core.answer.prompt import (
    build_citations as build_citations,
)
from rag_core.answer.prompt import (
    build_context as build_context,
)
from rag_core.answer.prompt import (
    build_prompt as build_prompt,
)
from rag_core.answer.prompt import (
    citation_problem as citation_problem,
)
from rag_core.answer.prompt import (
    cited_indices as cited_indices,
)
from rag_core.chunking.chunker import Chunk
from rag_core.config import get_settings
from rag_core.search import reranker as rerank_mod
from rag_core.search.index import WEAK_MATCH_DENSE, ChunkIndex, SearchHit

if TYPE_CHECKING:
    from collections.abc import Callable

    from rag_core.search.embedder import EmbedderLike
    from rag_core.search.reranker import RerankerLike

logger = logging.getLogger(__name__)

NO_ANSWER_TEXT = "Không tìm thấy thông tin trong tài liệu đã nạp."
LLM_ERROR_TEXT = "Lỗi gọi LLM, vui lòng thử lại."


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    text: str
    citations: tuple[Citation, ...]
    hits: tuple[SearchHit, ...]
    refused: bool
    reason: str | None
    rewritten_question: str | None = None


def retrieve(
    question: str,
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    top_k: int,
    embedder: "EmbedderLike | None" = None,
    index: ChunkIndex | None = None,
    *,
    reranker: "RerankerLike | None" = None,
    min_dense: float | None = None,
    tags: Sequence[str] = (),
    tag_mode: str = "any",
    document_ids: Sequence[str] = (),
) -> list[SearchHit]:
    from rag_core.search.index import ChunkIndex

    if embedder is None:
        from rag_core.search.embedder import get_embedder

        embedder = get_embedder()
    if index is None:
        index = ChunkIndex(chunks, vectors)
    active = reranker if reranker is not None else rerank_mod.get_reranker()
    weak_threshold = WEAK_MATCH_DENSE if min_dense is None else min_dense
    return rerank_mod.search_with_rerank(
        index,
        question,
        embedder.embed([question])[0],
        top_k=top_k,
        reranker=active,
        weak_threshold=weak_threshold,
        tags=tags,
        tag_mode=tag_mode,
        document_ids=document_ids,
    )


def _log_answer(result: Answer, started: float) -> None:
    logger.info(
        "answer refused=%s reason=%s citations=%d hits=%d %.1fs",
        result.refused,
        result.reason or "-",
        len(result.citations),
        len(result.hits),
        time.perf_counter() - started,
    )


def _refusal_events(reason: str) -> Iterator[dict[str, Any]]:
    yield {"type": "citations", "citations": ()}
    yield {"type": "delta", "text": NO_ANSWER_TEXT}
    yield {"type": "done", "refused": True, "reason": reason}


def _refusal(
    question: str,
    reason: str,
    hits: Sequence[SearchHit] = (),
    rewritten_question: str | None = None,
) -> Answer:
    # Không trả citation khi từ chối: nguồn chỉ có nghĩa khi có câu trả lời.
    return Answer(
        question=question,
        text=NO_ANSWER_TEXT,
        citations=(),
        hits=tuple(hits),
        refused=True,
        reason=reason,
        rewritten_question=rewritten_question,
    )


def _prepare_turn(
    question: str,
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    *,
    top_k: int,
    min_dense: float | None,
    min_rerank: float | None,
    tags: Sequence[str],
    tag_mode: str,
    document_ids: Sequence[str],
    history: Sequence[HistoryTurn],
    embedder: "EmbedderLike | None",
    index: ChunkIndex | None,
    reranker: "RerankerLike | None",
    rewrite_fn: "Callable[[list[dict[str, str]]], str] | None",
) -> tuple[list[SearchHit], str | None, str | None]:
    settings = get_settings()
    threshold = settings.answer_min_dense if min_dense is None else min_dense
    rerank_threshold = settings.answer_min_rerank if min_rerank is None else min_rerank
    search_query, rewritten = rewrite_query(question, history, chat_fn=rewrite_fn)
    hits = retrieve(
        search_query,
        chunks,
        vectors,
        top_k,
        embedder,
        index,
        reranker=reranker,
        min_dense=threshold,
        tags=tags,
        tag_mode=tag_mode,
        document_ids=document_ids,
    )
    if not hits:
        return [], "no_hits", rewritten
    if rerank_mod.is_weak_hit(hits[0], threshold, rerank_threshold):
        return hits, "weak_match", rewritten
    return hits, None, rewritten


def answer(
    question: str,
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    *,
    top_k: int = 5,
    min_dense: float | None = None,
    min_rerank: float | None = None,
    tags: Sequence[str] = (),
    tag_mode: str = "any",
    document_ids: Sequence[str] = (),
    history: Sequence[HistoryTurn] = (),
    embedder: "EmbedderLike | None" = None,
    index: ChunkIndex | None = None,
    reranker: "RerankerLike | None" = None,
    chat_fn: "Callable[[list[dict[str, str]]], str] | None" = None,
    rewrite_fn: "Callable[[list[dict[str, str]]], str] | None" = None,
) -> Answer:
    """Trả lời một câu hỏi; từ chối trước khi gọi LLM nếu thiếu căn cứ."""
    started = time.perf_counter()
    hits, refuse_reason, rewritten = _prepare_turn(
        question,
        chunks,
        vectors,
        top_k=top_k,
        min_dense=min_dense,
        min_rerank=min_rerank,
        tags=tags,
        tag_mode=tag_mode,
        document_ids=document_ids,
        history=history,
        embedder=embedder,
        index=index,
        reranker=reranker,
        rewrite_fn=rewrite_fn or chat_fn,
    )
    if refuse_reason is not None:
        result = _refusal(question, refuse_reason, hits, rewritten_question=rewritten)
    else:
        messages = build_prompt(question, hits, get_settings().max_context_chars, history=history)
        try:
            text = (chat_fn or llm.chat)(messages).strip()
        except llm.LlmError as exc:
            logger.warning("LLM lỗi: %s", exc)
            result = _refusal(question, "llm_error", hits, rewritten_question=rewritten)
        else:
            if not text or text.startswith(REFUSAL_MARKER):
                result = _refusal(question, "llm_empty", hits, rewritten_question=rewritten)
            else:
                result = Answer(
                    question=question,
                    text=text,
                    citations=build_citations(hits),
                    hits=tuple(hits),
                    refused=False,
                    reason=citation_problem(text, len(hits)),
                    rewritten_question=rewritten,
                )
    _log_answer(result, started)
    return result


def answer_stream(
    question: str,
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    *,
    top_k: int = 5,
    min_dense: float | None = None,
    min_rerank: float | None = None,
    tags: Sequence[str] = (),
    tag_mode: str = "any",
    document_ids: Sequence[str] = (),
    history: Sequence[HistoryTurn] = (),
    embedder: "EmbedderLike | None" = None,
    index: ChunkIndex | None = None,
    reranker: "RerankerLike | None" = None,
    stream_fn: "Callable[[list[dict[str, str]]], Iterator[str]] | None" = None,
    rewrite_fn: "Callable[[list[dict[str, str]]], str] | None" = None,
) -> Iterator[dict[str, Any]]:
    """Như answer() nhưng yield event: citations → delta* → done (có thể có error)."""
    started = time.perf_counter()
    hits, refuse_reason, rewritten = _prepare_turn(
        question,
        chunks,
        vectors,
        top_k=top_k,
        min_dense=min_dense,
        min_rerank=min_rerank,
        tags=tags,
        tag_mode=tag_mode,
        document_ids=document_ids,
        history=history,
        embedder=embedder,
        index=index,
        reranker=reranker,
        rewrite_fn=rewrite_fn,
    )
    if refuse_reason is not None:
        logger.info(
            "answer_stream refused=true reason=%s %.1fs",
            refuse_reason,
            time.perf_counter() - started,
        )
        yield from _refusal_events(refuse_reason)
        return

    messages = build_prompt(question, hits, get_settings().max_context_chars, history=history)
    cite_event: dict[str, Any] = {"type": "citations", "citations": build_citations(hits)}
    if rewritten is not None:
        cite_event["rewritten_question"] = rewritten
    yield cite_event
    parts: list[str] = []
    head = ""
    decided = False
    try:
        for delta in (stream_fn or llm.stream_chat)(messages):
            parts.append(delta)
            if decided:
                yield {"type": "delta", "text": delta}
                continue
            head += delta
            if len(head) < len(REFUSAL_MARKER) and "\n" not in head:
                continue
            decided = True
            if head.lstrip().startswith(REFUSAL_MARKER):
                break
            yield {"type": "delta", "text": head}
    except llm.LlmError as exc:
        logger.warning("LLM stream lỗi: %s", exc)
        yield {"type": "error", "message": LLM_ERROR_TEXT}
        yield {"type": "done", "refused": True, "reason": "llm_error"}
        return

    text = "".join(parts).strip()
    if not text or text.startswith(REFUSAL_MARKER):
        yield {"type": "done", "refused": True, "reason": "llm_empty"}
        return
    if not decided:
        yield {"type": "delta", "text": text}
    logger.info(
        "answer_stream refused=false citations=%d %.1fs",
        len(hits),
        time.perf_counter() - started,
    )
    yield {"type": "done", "refused": False, "reason": citation_problem(text, len(hits))}
