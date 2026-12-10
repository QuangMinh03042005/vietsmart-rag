"""CLI chạy thử core trên PDF thật: parse -> chunk -> (tuỳ chọn) embed.

Dùng: rag-core --show 2  (sau khi cài editable)
hoặc: python -m rag_core.cli --show 2  (đứng ở src/rag-core)
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

from rag_core.chunker import Chunk, build_embed_text, chunk_document
from rag_core.config import get_settings
from rag_core.dump import DocSummary, summarize, write_chunks, write_summary
from rag_core.index import ChunkIndex, SearchHit
from rag_core.pdf import PdfTextError, read_pdf_pages, write_markdown

DEFAULT_TARGET = get_settings().data_dir.parent / "raw" / "pdf"


def _collect_pdfs(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(target.glob("*.pdf"))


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
        preview = chunk.text.replace("\n", " ")[:150]
        print(f"  [#{chunk.ordinal} tr.{chunk.page_from}-{chunk.page_to}] {chunk.section_path}")
        print(f"      {preview}...")


def _print_hits(query: str, hits: list[SearchHit]) -> None:
    print(f"\n=== Truy vấn: {query} ===")
    if not hits:
        print("  (không có kết quả)")
        return
    for hit in hits:
        chunk = hit.chunk
        snippet = chunk.text.replace("\n", " ")[:180]
        flag = "  [weak]" if hit.weak_match else ""
        print(
            f"[{hit.rank}] fused={hit.score_fused:.4f} dense={hit.score_dense:.3f} "
            f"bm25={hit.score_bm25:.2f}{flag}"
        )
        print(f"    {chunk.section_path} | tr.{chunk.page_from}-{chunk.page_to}")
        print(f"    {snippet}...")


def _run_search(
    query: str,
    chunks: list[Chunk],
    texts: list[str],
    top_k: int,
    dense_weight: float | None,
    bm25_weight: float | None,
) -> None:
    from rag_core.embedcache import load_or_embed
    from rag_core.embedder import get_embedder
    from rag_core.index import BM25_WEIGHT, DENSE_WEIGHT

    if not chunks:
        print("\nKhông có chunk nào để tìm kiếm.")
        return
    settings = get_settings()
    embedder = get_embedder()
    started = time.perf_counter()
    vectors = load_or_embed(texts, settings.embedding_cache, embedder)
    index = ChunkIndex(chunks, vectors)
    query_vector = embedder.embed([query])[0]
    elapsed = time.perf_counter() - started
    hits = index.search(
        query,
        query_vector,
        top_k=top_k,
        dense_weight=DENSE_WEIGHT if dense_weight is None else dense_weight,
        bm25_weight=BM25_WEIGHT if bm25_weight is None else bm25_weight,
    )
    _print_hits(query, hits)
    print(f"\nChỉ mục in-memory: {len(index)} chunk, chuẩn bị + truy vấn {elapsed:.1f}s")


def _run_eval(
    questions_path: Path,
    chunks: list[Chunk],
    texts: list[str],
    top_k: int,
    dense_weight: float | None,
    bm25_weight: float | None,
) -> None:
    from rag_core.embedcache import load_or_embed
    from rag_core.embedder import get_embedder
    from rag_core.eval import evaluate, format_report, load_questions, save_report
    from rag_core.index import BM25_WEIGHT, DENSE_WEIGHT

    if not chunks:
        raise SystemExit("Không có chunk nào để eval")
    settings = get_settings()
    questions = load_questions(questions_path)
    embedder = get_embedder()
    vectors = load_or_embed(texts, settings.embedding_cache, embedder)
    index = ChunkIndex(chunks, vectors)
    started = time.perf_counter()
    report = evaluate(
        index,
        embedder,
        questions,
        top_k=top_k,
        dense_weight=DENSE_WEIGHT if dense_weight is None else dense_weight,
        bm25_weight=BM25_WEIGHT if bm25_weight is None else bm25_weight,
    )
    elapsed = time.perf_counter() - started
    print(format_report(report))
    report_path = settings.data_dir / "eval_report.json"
    save_report(report, report_path)
    print(f"\nĐã lưu: {report_path} ({elapsed:.1f}s)")


def main() -> None:
    # console Windows mặc định cp1252 -> ép UTF-8 để in tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Chạy core RAG trên PDF text layer.")
    parser.add_argument(
        "target", nargs="?", default=str(DEFAULT_TARGET), help="file hoặc thư mục PDF"
    )
    parser.add_argument("--show", type=int, default=2, help="số chunk in ra mỗi file")
    parser.add_argument("--embed", action="store_true", help="chạy embedder (tải model lần đầu)")
    parser.add_argument("--save-md", action="store_true", help="lưu markdown đã parse vào data")
    parser.add_argument(
        "--save-chunks", action="store_true", help="xuất chunk ra data/rag-core/chunks để review"
    )
    parser.add_argument("--search", help="chạy tìm kiếm hybrid với câu truy vấn này")
    parser.add_argument("--top-k", type=int, default=5, help="số kết quả trả về (mặc định 5)")
    parser.add_argument("--eval", help="chạy eval retrieval với file câu hỏi JSON")
    parser.add_argument("--dense-weight", type=float, help="trọng số dense trong RRF khi eval")
    parser.add_argument("--bm25-weight", type=float, help="trọng số BM25 trong RRF khi eval")
    args = parser.parse_args()

    settings = get_settings()
    paths = _collect_pdfs(Path(args.target))
    if not paths:
        raise SystemExit(f"Không tìm thấy PDF nào trong {args.target}")

    all_texts: list[str] = []
    all_chunks: list[Chunk] = []
    summaries: list[DocSummary] = []
    started = time.perf_counter()
    for path in paths:
        try:
            pages = read_pdf_pages(path)
        except PdfTextError as exc:
            print(f"\n!!! {exc}")
            continue
        if args.save_md:
            write_markdown(pages, settings.md_dir / f"{path.stem}.md")
        chunks = chunk_document(
            pages,
            title=path.stem,
            max_chars=settings.max_chunk_chars,
            overlap_chars=settings.chunk_overlap_chars,
            min_chars=settings.min_chunk_chars,
        )
        chars = sum(len(page.markdown) for page in pages)
        _print_chunks(path, chunks, len(pages), chars, args.show)
        all_texts.extend(build_embed_text(chunk, path.stem) for chunk in chunks)
        all_chunks.extend(chunks)
        if args.save_chunks:
            json_path, md_path = write_chunks(path.stem, chunks, settings.chunks_dir)
            summaries.append(summarize(path.stem, len(pages), chunks))
            print(f"  ↳ đã ghi {json_path.name} và {md_path.name}")

    parse_seconds = time.perf_counter() - started
    print(f"\nTổng: {len(paths)} file, {len(all_texts)} chunk, parse+chunk {parse_seconds:.1f}s")

    if args.save_chunks:
        summary_path = write_summary(summaries, settings.chunks_dir)
        print(f"Đã ghi tổng hợp: {summary_path}")

    if args.search:
        _run_search(
            args.search,
            all_chunks,
            all_texts,
            args.top_k,
            args.dense_weight,
            args.bm25_weight,
        )

    if args.eval:
        _run_eval(
            Path(args.eval),
            all_chunks,
            all_texts,
            args.top_k,
            args.dense_weight,
            args.bm25_weight,
        )

    if args.embed:
        from rag_core.embedder import get_embedder

        embedder = get_embedder()
        embed_started = time.perf_counter()
        vectors = embedder.embed(all_texts)
        elapsed = time.perf_counter() - embed_started
        print(
            f"Embedding: shape={vectors.shape} dtype={vectors.dtype} "
            f"norm=[{vectors.sum(axis=1).min():.3f}..{vectors.sum(axis=1).max():.3f}] "
            f"thời_gian={elapsed:.1f}s"
        )


if __name__ == "__main__":
    main()
