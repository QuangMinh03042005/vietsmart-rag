"""Các lệnh của CLI: preview, ingest, search, eval.

Luồng và lệnh chạy: docs/rag-core/index.md mục 5.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from rag_core.chunking.chunker import Chunk, build_embed_text, chunk_document
from rag_core.chunking.dump import summarize, write_chunks, write_summary
from rag_core.config import Settings, get_settings
from rag_core.errors import DocumentError
from rag_core.readers.pdf import PdfTextError, write_markdown
from rag_core.readers.registry import SUPPORTED_SUFFIXES, read_document_pages
from rag_core.search.index import BM25_WEIGHT, DENSE_WEIGHT, ChunkIndex, SearchHit
from rag_core.search.reranker import get_reranker, search_with_rerank
from rag_core.storage.store import Store

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from rag_core.answer.rag import Citation
    from rag_core.chunking.dump import DocSummary


def collect_documents(target: Path) -> list[Path]:
    """Danh sách tài liệu (pdf/docx/xlsx) cần xử lý."""
    if target.is_file():
        paths = [target]
    else:
        paths = sorted(
            path for path in target.rglob("*") if path.suffix.lower() in SUPPORTED_SUFFIXES
        )
    if not paths:
        raise SystemExit(f"Không tìm thấy tài liệu nào trong {target}")
    return paths


def _weights(dense_weight: float | None, bm25_weight: float | None) -> tuple[float, float]:
    return (
        DENSE_WEIGHT if dense_weight is None else dense_weight,
        BM25_WEIGHT if bm25_weight is None else bm25_weight,
    )


def preview(
    paths: list[Path],
    *,
    show: int,
    save_md: bool,
    save_chunks: bool,
    embed: bool,
    ocr: bool,
    force_ocr: bool,
) -> None:
    """Parse + chunk (chưa ghi DB) để xem nhanh ranh giới chunk."""
    settings = get_settings()
    all_texts: list[str] = []
    summaries: list[DocSummary] = []
    started = time.perf_counter()
    for path in paths:
        try:
            pages = read_document_pages(path, ocr=ocr, force_ocr=force_ocr)
        except DocumentError as exc:
            print(f"\n!!! {exc}")
            continue
        if save_md:
            write_markdown(pages, settings.md_dir / f"{path.stem}.md")
        chunks = chunk_document(
            pages,
            title=path.stem,
            max_chars=settings.max_chunk_chars,
            overlap_chars=settings.chunk_overlap_chars,
            min_chars=settings.min_chunk_chars,
        )
        chars = sum(len(page.markdown) for page in pages)
        _print_chunks(path, chunks, len(pages), chars, show)
        all_texts.extend(build_embed_text(chunk, path.stem) for chunk in chunks)
        if save_chunks:
            json_path, md_path = write_chunks(path.stem, chunks, settings.chunks_dir)
            summaries.append(summarize(path.stem, len(pages), chunks))
            print(f"  ↳ đã ghi {json_path.name} và {md_path.name}")

    elapsed = time.perf_counter() - started
    print(f"\nTổng: {len(paths)} file, {len(all_texts)} chunk, parse+chunk {elapsed:.1f}s")
    if save_chunks:
        print(f"Đã ghi tổng hợp: {write_summary(summaries, settings.chunks_dir)}")
    if embed:
        _print_embedding(all_texts)


def ingest(
    paths: list[Path], *, force: bool = False, ocr: bool | None = None, force_ocr: bool = False
) -> None:
    """Ingest PDF vào SQLite qua ingest_file; trùng sha256 thì bỏ qua (trừ force)."""
    from rag_core.storage.ingest import ingest_file

    settings = get_settings()
    store = Store(settings.db_path)
    added = skipped = failed = 0
    started = time.perf_counter()
    try:
        for path in paths:
            try:
                result = ingest_file(
                    store,
                    settings,
                    path,
                    force=force,
                    ocr=ocr,
                    force_ocr=force_ocr,
                )
            except PdfTextError as exc:
                failed += 1
                print(f"!!! {exc}")
                continue
            if result.deduped:
                skipped += 1
                print(f"bỏ qua (đã có): {path.name} -> {result.document_id[:8]}")
            else:
                added += 1
                print(
                    f"nạp: {path.name} | {result.chunk_count} chunk | id {result.document_id[:8]}"
                )
        stats = store.stats()
    finally:
        store.close()
    elapsed = time.perf_counter() - started
    print(
        f"\nIngest: thêm {added}, bỏ qua {skipped}, lỗi {failed} | "
        f"{stats.documents} tài liệu, {stats.chunks} chunk, "
        f"DB {stats.db_bytes / 1024:.0f} KB | {elapsed:.1f}s"
    )


def load_corpus(settings: Settings | None = None) -> tuple[list[Chunk], np.ndarray]:
    """Nạp corpus đã ingest từ SQLite; chưa có DB thì hướng dẫn chạy ingest."""
    settings = settings or get_settings()
    if not settings.db_path.is_file():
        raise SystemExit(f"Chưa có {settings.db_path}. Chạy trước: rag-core --ingest")
    with Store(settings.db_path) as store:
        chunks, vectors = store.load_corpus()
        stale = store.check_compat(settings.embed_model)
    if not chunks:
        raise SystemExit("DB chưa có chunk nào. Chạy: rag-core --ingest")
    logger.info("corpus loaded chunks=%d stale=%d", len(chunks), len(stale))
    if stale:
        print(f"CẢNH BÁO: {len(stale)} tài liệu cần re-ingest (model/pipeline khác hiện tại).")
        print(f"  ví dụ: {stale[0]}")
    return chunks, vectors


def search(
    query: str,
    chunks: list[Chunk],
    vectors: np.ndarray,
    *,
    top_k: int,
    dense_weight: float | None,
    bm25_weight: float | None,
) -> None:
    from rag_core.search.embedder import get_embedder

    started = time.perf_counter()
    index = ChunkIndex(chunks, vectors)
    query_vector = get_embedder().embed([query])[0]
    dense, bm25 = _weights(dense_weight, bm25_weight)
    hits = search_with_rerank(
        index,
        query,
        query_vector,
        top_k=top_k,
        dense_weight=dense,
        bm25_weight=bm25,
        reranker=get_reranker(),
    )
    top = hits[0] if hits else None
    logger.info(
        "search q_len=%d top_k=%d hits=%d top=%s weak=%s rerank=%s %.1fms",
        len(query),
        top_k,
        len(hits),
        f"{top.score_dense:.3f}" if top else "-",
        top.weak_match if top else "-",
        f"{top.score_rerank:.3f}" if top and top.score_rerank is not None else "-",
        (time.perf_counter() - started) * 1000,
    )
    _print_hits(query, hits)
    elapsed = time.perf_counter() - started
    print(f"\nChỉ mục: {len(index)} chunk, dựng index + truy vấn {elapsed:.2f}s")


def run_eval(
    questions_path: Path,
    chunks: list[Chunk],
    vectors: np.ndarray,
    *,
    top_k: int,
    dense_weight: float | None,
    bm25_weight: float | None,
    split: str = "all",
    domain: str = "",
) -> None:
    from rag_core.eval.retrieval import evaluate, format_report, load_questions, save_report
    from rag_core.search.embedder import get_embedder

    settings = get_settings()
    questions = [
        question
        for question in load_questions(questions_path)
        if (split == "all" or question.split == split) and (not domain or question.domain == domain)
    ]
    if not questions:
        raise SystemExit("Không có câu hỏi nào khớp filter split/domain")
    embedder = get_embedder()
    index = ChunkIndex(chunks, vectors)
    resolved_dense, resolved_bm25 = _weights(dense_weight, bm25_weight)
    started = time.perf_counter()
    report = evaluate(
        index,
        embedder,
        questions,
        top_k=top_k,
        dense_weight=resolved_dense,
        bm25_weight=resolved_bm25,
        reranker=get_reranker(),
    )
    elapsed = time.perf_counter() - started
    print(format_report(report))
    report_path = settings.data_dir / "eval_report.json"
    save_report(report, report_path)
    print(f"\nĐã lưu: {report_path} ({elapsed:.1f}s)")


def ask(
    question: str,
    chunks: list[Chunk],
    vectors: np.ndarray,
    *,
    top_k: int,
    stream: bool,
    min_dense: float | None,
) -> None:
    """Hỏi đáp trên corpus đã nạp, in citation trước câu trả lời."""
    from rag_core.answer import rag

    print(f"\n=== Hỏi: {question} ===")
    if stream:
        for event in rag.answer_stream(question, chunks, vectors, top_k=top_k, min_dense=min_dense):
            kind = event["type"]
            if kind == "citations":
                _print_citations(event["citations"])
            elif kind == "delta":
                print(event["text"], end="", flush=True)
            elif kind == "error":
                print(f"\n[{event['message']}]")
            elif kind == "done":
                print()
                _print_flags(bool(event["refused"]), event["reason"])
        return

    result = rag.answer(question, chunks, vectors, top_k=top_k, min_dense=min_dense)
    _print_citations(result.citations)
    print(f"\n{result.text}")
    _print_flags(result.refused, result.reason)


def _print_citations(citations: Sequence[Citation]) -> None:
    if not citations:
        return
    print("Nguồn:")
    for item in citations:
        flag = "" if item.verified else "  [scan]"
        print(
            f"  [{item.index}] {item.document} | {item.section_path} | "
            f"tr.{item.page_from}-{item.page_to}{flag}"
        )


def _print_flags(refused: bool, reason: str | None) -> None:
    if refused:
        print(f"[từ chối trả lời: {reason}]")
    elif reason:
        print(f"[cảnh báo citation: {reason}]")


def _print_chunks(path: Path, chunks: list[Chunk], pages: int, chars: int, show: int) -> None:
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


def _print_hits(query: str, hits: list[SearchHit]) -> None:
    print(f"\n=== Truy vấn: {query} ===")
    if not hits:
        print("  (không có kết quả)")
        return
    for hit in hits:
        chunk = hit.chunk
        text = chunk.text.replace("\n", " ")[:180]
        flag = "  [weak]" if hit.weak_match else ""
        rerank = f" rerank={hit.score_rerank:.4f}" if hit.score_rerank is not None else ""
        print(
            f"[{hit.rank}] fused={hit.score_fused:.4f} dense={hit.score_dense:.3f} "
            f"bm25={hit.score_bm25:.2f}{rerank}{flag}"
        )
        print(f"    {chunk.section_path} | tr.{chunk.page_from}-{chunk.page_to}")
        print(f"    {text}...")


def _print_embedding(texts: list[str]) -> None:
    from rag_core.search.embedder import get_embedder

    embedder = get_embedder()
    started = time.perf_counter()
    vectors = embedder.embed(texts)
    elapsed = time.perf_counter() - started
    print(f"Embedding: shape={vectors.shape} dtype={vectors.dtype} thời_gian={elapsed:.1f}s")
