"""Các lệnh của CLI: preview, ingest, search, eval.

Luồng và lệnh chạy: docs/rag-core/index.md mục 5.
"""

from __future__ import annotations

import hashlib
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from rag_core.chunker import Chunk, build_embed_text, chunk_document
from rag_core.config import Settings, get_settings
from rag_core.dump import summarize, write_chunks, write_summary
from rag_core.index import BM25_WEIGHT, DENSE_WEIGHT, ChunkIndex, SearchHit
from rag_core.pdf import PdfTextError, read_pdf_pages, write_markdown
from rag_core.store import NewDocument, Store

if TYPE_CHECKING:
    from rag_core.dump import DocSummary
    from rag_core.rag import Citation


def collect_pdfs(target: Path) -> list[Path]:
    """Danh sách PDF cần xử lý; rỗng thì dừng với thông báo rõ."""
    paths = [target] if target.is_file() else sorted(target.glob("*.pdf"))
    if not paths:
        raise SystemExit(f"Không tìm thấy PDF nào trong {target}")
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
) -> None:
    """Parse + chunk (chưa ghi DB) để xem nhanh ranh giới chunk."""
    settings = get_settings()
    all_texts: list[str] = []
    summaries: list[DocSummary] = []
    started = time.perf_counter()
    for path in paths:
        try:
            pages = read_pdf_pages(path)
        except PdfTextError as exc:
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


def ingest(paths: list[Path], *, force: bool = False) -> None:
    """Parse + chunk + embed + ghi SQLite; trùng sha256 thì bỏ qua (trừ force)."""
    from rag_core.embedcache import load_or_embed
    from rag_core.embedder import get_embedder

    settings = get_settings()
    embedder = None
    store = Store(settings.db_path)
    added = skipped = failed = 0
    started = time.perf_counter()
    try:
        for path in paths:
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            existing = store.find_by_sha(sha256)
            if existing is not None and not force:
                skipped += 1
                print(f"bỏ qua (đã có): {path.name} -> {existing.id[:8]}")
                continue
            try:
                pages = read_pdf_pages(path)
            except PdfTextError as exc:
                failed += 1
                print(f"!!! {exc}")
                continue
            chunks = chunk_document(
                pages,
                title=path.stem,
                max_chars=settings.max_chunk_chars,
                overlap_chars=settings.chunk_overlap_chars,
                min_chars=settings.min_chunk_chars,
            )
            if embedder is None:  # chỉ nạp model khi thật sự có file mới
                embedder = get_embedder()
            texts = [build_embed_text(chunk, path.stem) for chunk in chunks]
            vectors = load_or_embed(texts, settings.embedding_cache, embedder)
            document_id = store.add_document(
                NewDocument(
                    sha256=sha256,
                    filename=path.name,
                    title=path.stem,
                    page_count=len(pages),
                    char_count=sum(len(page.markdown) for page in pages),
                    metadata={"source": str(path)},
                ),
                chunks,
                vectors,
                embedding_model=settings.embed_model,
                force=force,
            )
            added += 1
            print(f"nạp: {path.name} | {len(chunks)} chunk | id {document_id[:8]}")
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
    from rag_core.embedder import get_embedder

    started = time.perf_counter()
    index = ChunkIndex(chunks, vectors)
    query_vector = get_embedder().embed([query])[0]
    hits = index.search(
        query,
        query_vector,
        top_k=top_k,
        dense_weight=_weights(dense_weight, bm25_weight)[0],
        bm25_weight=_weights(dense_weight, bm25_weight)[1],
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
) -> None:
    from rag_core.embedder import get_embedder
    from rag_core.eval import evaluate, format_report, load_questions, save_report

    settings = get_settings()
    questions = load_questions(questions_path)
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
    from rag_core import rag

    print(f"\n=== Hỏi: {question} ===")
    if stream:
        for event in rag.answer_stream(question, chunks, vectors, top_k=top_k, min_dense=min_dense):
            kind = event["type"]
            if kind == "citations":
                _print_citations(event["citations"])
            elif kind == "delta":
                print(event["text"], end="", flush=True)
            else:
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
        print(
            f"  [{item.index}] {item.document} | {item.section_path} | "
            f"tr.{item.page_from}-{item.page_to}"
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
        print(
            f"[{hit.rank}] fused={hit.score_fused:.4f} dense={hit.score_dense:.3f} "
            f"bm25={hit.score_bm25:.2f}{flag}"
        )
        print(f"    {chunk.section_path} | tr.{chunk.page_from}-{chunk.page_to}")
        print(f"    {text}...")


def _print_embedding(texts: list[str]) -> None:
    from rag_core.embedder import get_embedder

    embedder = get_embedder()
    started = time.perf_counter()
    vectors = embedder.embed(texts)
    elapsed = time.perf_counter() - started
    print(f"Embedding: shape={vectors.shape} dtype={vectors.dtype} thời_gian={elapsed:.1f}s")
