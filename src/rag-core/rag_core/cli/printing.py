"""Các hàm định dạng và in kết quả cho CLI."""

import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from rag_core.chunking.chunker import Chunk
from rag_core.search.index import SearchHit

if TYPE_CHECKING:
    from rag_core.answer.rag import Citation


def print_citations(citations: Sequence["Citation"]) -> None:
    if not citations:
        return
    print("Nguồn:")
    for item in citations:
        flag = "" if item.verified else "  [scan]"
        tag_str = f"  tags={','.join(item.tags)}" if item.tags else ""
        print(
            f"  [{item.index}] {item.document} | {item.section_path} | "
            f"tr.{item.page_from}-{item.page_to}{flag}{tag_str}"
        )


def print_flags(refused: bool, reason: str | None) -> None:
    if refused:
        print(f"[từ chối trả lời: {reason}]")
    elif reason:
        print(f"[cảnh báo citation: {reason}]")


def print_chunks(path: Path, chunks: list[Chunk], pages: int, chars: int, show: int) -> None:
    sizes = [len(chunk.text) for chunk in chunks]
    sections = len({chunk.section_path for chunk in chunks})
    average = statistics.mean(sizes) if sizes else 0
    print(f"\n=== {path.name} ===")
    print(
        f"trang={pages} ký_tự={chars} chunk={len(chunks)} "
        f"section={sections} dài_tb={average:.0f} dài_max={max(sizes, default=0)}"
    )
    for chunk in chunks[:show]:
        text = chunk.text.replace("\n", " ")[:150]
        print(f"  [#{chunk.ordinal} tr.{chunk.page_from}-{chunk.page_to}] {chunk.section_path}")
        print(f"      {text}...")


def print_hits(query: str, hits: list[SearchHit]) -> None:
    print(f"\n=== Truy vấn: {query} ===")
    if not hits:
        print("  (không có kết quả)")
        return
    for hit in hits:
        chunk = hit.chunk
        text = chunk.text.replace("\n", " ")[:180]
        flag = "  [weak]" if hit.weak_match else ""
        rerank = f" rerank={hit.score_rerank:.4f}" if hit.score_rerank is not None else ""
        tag_str = f" tags={','.join(chunk.tags)}" if chunk.tags else ""
        print(
            f"[{hit.rank}] fused={hit.score_fused:.4f} dense={hit.score_dense:.3f} "
            f"bm25={hit.score_bm25:.2f}{rerank}{flag}{tag_str}"
        )
        print(f"    {chunk.section_path} | tr.{chunk.page_from}-{chunk.page_to}")
        print(f"    {text}...")


def print_embedding(texts: list[str]) -> None:
    from rag_core.search.embedder import get_embedder

    embedder = get_embedder()
    started = time.perf_counter()
    vectors = embedder.embed(texts)
    elapsed = time.perf_counter() - started
    print(f"Embedding: shape={vectors.shape} dtype={vectors.dtype} thời_gian={elapsed:.1f}s")
