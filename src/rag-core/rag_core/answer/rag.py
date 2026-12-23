"""Retrieve → prompt → LLM → câu trả lời kèm trích dẫn.

Chi tiết: docs/rag-core/answer.md
"""

import logging
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from rag_core.answer import llm
from rag_core.chunking.chunker import Chunk
from rag_core.config import get_settings
from rag_core.search import reranker as rerank_mod
from rag_core.search.index import WEAK_MATCH_DENSE, ChunkIndex, SearchHit

if TYPE_CHECKING:
    from collections.abc import Callable

    from rag_core.search.embedder import EmbedderLike
    from rag_core.search.reranker import RerankerLike

logger = logging.getLogger(__name__)

REFUSAL_MARKER = "KHÔNG_TÌM_THẤY"
NO_ANSWER_TEXT = "Không tìm thấy thông tin trong tài liệu đã nạp."
LLM_ERROR_TEXT = "Lỗi gọi LLM, vui lòng thử lại."
_CITATION_RE = re.compile(r"\[(\d+)\]")
SNIPPET_CHARS = 200

SYSTEM_PROMPT = (
    "Bạn là trợ lý tra cứu văn bản pháp quy Việt Nam. Chỉ dùng NGỮ CẢNH được cung cấp.\n"
    "- Trả lời ngắn gọn, đúng câu hỏi, bằng tiếng Việt.\n"
    "- Sau mỗi ý phải ghi nguồn dạng [n] theo số ghi trong ngữ cảnh.\n"
    "- Không suy đoán ngoài ngữ cảnh, không bịa số hiệu hay ngày tháng.\n"
    '- Nếu nguồn ghi "scan" (bản chụp, độ tin cậy thấp), nói rõ điều đó khi trích dẫn.\n'
    f"- Nếu ngữ cảnh không chứa câu trả lời, trả đúng một dòng: {REFUSAL_MARKER}"
)


@dataclass(frozen=True, slots=True)
class Citation:
    index: int
    document: str
    section_path: str
    page_from: int
    page_to: int
    snippet: str
    verified: bool = True
    tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    text: str
    citations: tuple[Citation, ...]
    hits: tuple[SearchHit, ...]
    refused: bool
    reason: str | None


def build_context(hits: Sequence[SearchHit], max_chars: int) -> str:
    """Ghép chunk thành ngữ cảnh có số [n], tôn trọng ngân sách ký tự."""
    blocks: list[str] = []
    budget = max_chars
    for hit in hits:
        chunk = hit.chunk
        quality = "" if chunk.verified else f" | scan, tin cậy {chunk.confidence:.2f}"
        header = (
            f"[{hit.rank}] ({chunk.document} | {chunk.section_path} | "
            f"tr.{chunk.page_from}-{chunk.page_to}{quality})"
        )
        if budget - len(header) <= 0:
            break
        text = chunk.text[: max(budget - len(header), 0)]
        blocks.append(f"{header}\n{text}")
        budget -= len(header) + len(text)
    return "\n\n".join(blocks)


def build_prompt(question: str, hits: Sequence[SearchHit], max_chars: int) -> list[dict[str, str]]:
    context = build_context(hits, max_chars)
    user = f"NGỮ CẢNH\n{context}\n\nCÂU HỎI: {question.strip()}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def build_citations(hits: Sequence[SearchHit]) -> tuple[Citation, ...]:
    return tuple(
        Citation(
            index=hit.rank,
            document=hit.chunk.document,
            section_path=hit.chunk.section_path,
            page_from=hit.chunk.page_from,
            page_to=hit.chunk.page_to,
            snippet=hit.chunk.text.replace("\n", " ")[:SNIPPET_CHARS],
            verified=hit.chunk.verified,
            tags=hit.chunk.tags,
        )
        for hit in hits
    )


MAX_CITATION_INDEX = 50


def cited_indices(text: str) -> list[int]:
    """Các số [n] hợp lệ (1..MAX_CITATION_INDEX) trong câu trả lời, giữ thứ tự."""
    return [int(v) for v in _CITATION_RE.findall(text) if 1 <= int(v) <= MAX_CITATION_INDEX]


def citation_problem(text: str, hit_count: int) -> str | None:
    """Trả mã lỗi nếu câu trả lời không dùng [n] hoặc dùng số ngoài phạm vi."""
    citations = cited_indices(text)
    if not citations:
        return "no_citation"
    if any(index > hit_count for index in citations):
        return "bad_citation"
    return None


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


def _refusal(question: str, reason: str, hits: Sequence[SearchHit] = ()) -> Answer:
    # Không trả citation khi từ chối: nguồn chỉ có nghĩa khi có câu trả lời.
    return Answer(
        question=question,
        text=NO_ANSWER_TEXT,
        citations=(),
        hits=tuple(hits),
        refused=True,
        reason=reason,
    )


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
    embedder: "EmbedderLike | None" = None,
    index: ChunkIndex | None = None,
    reranker: "RerankerLike | None" = None,
    chat_fn: "Callable[[list[dict[str, str]]], str] | None" = None,
) -> Answer:
    """Trả lời một câu hỏi; từ chối trước khi gọi LLM nếu thiếu căn cứ."""
    settings = get_settings()
    started = time.perf_counter()
    threshold = settings.answer_min_dense if min_dense is None else min_dense
    rerank_threshold = settings.answer_min_rerank if min_rerank is None else min_rerank
    hits = retrieve(
        question,
        chunks,
        vectors,
        top_k,
        embedder,
        index,
        reranker=reranker,
        min_dense=threshold,
        tags=tags,
        tag_mode=tag_mode,
    )
    if not hits:
        result = _refusal(question, "no_hits")
    elif rerank_mod.is_weak_hit(hits[0], threshold, rerank_threshold):
        result = _refusal(question, "weak_match", hits)
    else:
        messages = build_prompt(question, hits, settings.max_context_chars)
        try:
            text = (chat_fn or llm.chat)(messages).strip()
        except llm.LlmError as exc:
            logger.warning("LLM lỗi: %s", exc)
            result = _refusal(question, "llm_error", hits)
        else:
            if not text or text.startswith(REFUSAL_MARKER):
                result = _refusal(question, "llm_empty", hits)
            else:
                result = Answer(
                    question=question,
                    text=text,
                    citations=build_citations(hits),
                    hits=tuple(hits),
                    refused=False,
                    reason=citation_problem(text, len(hits)),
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
    embedder: "EmbedderLike | None" = None,
    index: ChunkIndex | None = None,
    reranker: "RerankerLike | None" = None,
    stream_fn: "Callable[[list[dict[str, str]]], Iterator[str]] | None" = None,
) -> Iterator[dict[str, Any]]:
    """Như answer() nhưng yield event: citations → delta* → done (có thể có error)."""
    settings = get_settings()
    threshold = settings.answer_min_dense if min_dense is None else min_dense
    rerank_threshold = settings.answer_min_rerank if min_rerank is None else min_rerank
    hits = retrieve(
        question,
        chunks,
        vectors,
        top_k,
        embedder,
        index,
        reranker=reranker,
        min_dense=threshold,
        tags=tags,
        tag_mode=tag_mode,
    )
    started = time.perf_counter()
    if not hits or rerank_mod.is_weak_hit(hits[0], threshold, rerank_threshold):
        logger.info(
            "answer_stream refused=true reason=%s %.1fs",
            "no_hits" if not hits else "weak_match",
            time.perf_counter() - started,
        )
        yield from _refusal_events("no_hits" if not hits else "weak_match")
        return

    messages = build_prompt(question, hits, settings.max_context_chars)
    yield {"type": "citations", "citations": build_citations(hits)}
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
