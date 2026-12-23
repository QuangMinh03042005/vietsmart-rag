"""CLI của rag-core: preview (mặc định), --ingest, --search, --eval.

Dùng: rag-core --ingest | rag-core --search "..." | rag-core --eval <questions.json>
"""

import argparse
import shutil
import sys
from pathlib import Path
from typing import TextIO

import numpy as np

from rag_core import __version__
from rag_core.chunking.chunker import Chunk
from rag_core.cli import commands
from rag_core.config import get_settings
from rag_core.logging import setup_logging

DEFAULT_TARGET = get_settings().data_dir.parent / "raw" / "pdf"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAG core cho PDF text layer tiếng Việt.")
    parser.add_argument("--version", action="version", version=f"rag-core {__version__}")
    parser.add_argument("--log-level", help="debug|info|warning (mặc định theo RAGCORE_LOG_LEVEL)")
    parser.add_argument(
        "target",
        nargs="?",
        default=str(DEFAULT_TARGET),
        help="file hoặc thư mục tài liệu (pdf/docx/xlsx)",
    )
    parser.add_argument("--ingest", action="store_true", help="nạp PDF vào SQLite")
    parser.add_argument("--ocr", action="store_true", help="bật OCR cho trang scan")
    parser.add_argument("--force-ocr", action="store_true", help="OCR cả trang có text layer")
    parser.add_argument("--clean-pages", action="store_true", help="xoá ảnh trang đã lưu")
    parser.add_argument(
        "--force", action="store_true", help="ingest lại cả file đã có (thay bản cũ)"
    )
    parser.add_argument(
        "--retag", action="store_true", help="gán nhãn lại chunk trong DB qua RAGCORE_TAGGER_URL"
    )
    parser.add_argument(
        "--only-untagged", action="store_true", help="chỉ gán nhãn chunk chưa có nhãn (--retag)"
    )
    parser.add_argument("--ask", help="hỏi đáp có trích dẫn trên corpus đã ingest")
    parser.add_argument("--stream", action="store_true", help="stream câu trả lời của --ask")
    parser.add_argument("--min-dense", type=float, help="ngưỡng dense tối thiểu để trả lời")
    parser.add_argument("--search", help="tìm kiếm hybrid trên corpus đã ingest")
    parser.add_argument("--tags", default="", help="lọc theo nhãn, cách nhau bởi dấu phẩy")
    parser.add_argument(
        "--tag-mode",
        choices=("any", "all"),
        default="any",
        help="kiểu lọc nhãn: any (OR) | all (AND)",
    )
    parser.add_argument("--eval", help="chạy eval retrieval với file câu hỏi JSON")
    parser.add_argument("--split", default="all", help="dev|test|all (mặc định all)")
    parser.add_argument("--domain", default="", help="lọc theo domain trong gold")
    parser.add_argument("--top-k", type=int, default=5, help="số kết quả trả về (mặc định 5)")
    parser.add_argument("--dense-weight", type=float, help="trọng số dense trong RRF")
    parser.add_argument("--bm25-weight", type=float, help="trọng số BM25 trong RRF")
    parser.add_argument("--show", type=int, default=2, help="số chunk in ra mỗi file (preview)")
    parser.add_argument("--save-md", action="store_true", help="lưu markdown đã parse (preview)")
    parser.add_argument(
        "--save-chunks", action="store_true", help="xuất chunk ra data/rag-core/chunks"
    )
    parser.add_argument("--embed", action="store_true", help="embed thử toàn bộ chunk (preview)")
    return parser


def _force_utf8(stream: TextIO) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")


def _run_query(args: argparse.Namespace, chunks: list[Chunk], vectors: np.ndarray) -> None:
    tags = [tag.strip() for tag in args.tags.split(",") if tag.strip()]
    if args.ask:
        commands.ask(
            args.ask,
            chunks,
            vectors,
            top_k=args.top_k,
            stream=args.stream,
            min_dense=args.min_dense,
            tags=tags,
            tag_mode=args.tag_mode,
        )
        return
    if args.search:
        commands.search(
            args.search,
            chunks,
            vectors,
            top_k=args.top_k,
            dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight,
            tags=tags,
            tag_mode=args.tag_mode,
        )
    if args.eval:
        commands.run_eval(
            Path(args.eval),
            chunks,
            vectors,
            top_k=args.top_k,
            dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight,
            split=args.split,
            domain=args.domain,
        )


def main() -> None:
    # console Windows mặc định cp1252 -> ép UTF-8 để in tiếng Việt
    _force_utf8(sys.stdout)
    _force_utf8(sys.stderr)
    args = _build_parser().parse_args()
    settings = get_settings()
    setup_logging(
        args.log_level or settings.log_level,
        json_mode=settings.log_json,
        log_file=settings.log_file,
    )

    if args.clean_pages:
        shutil.rmtree(settings.pages_dir, ignore_errors=True)
        print(f"Đã xoá ảnh trang: {settings.pages_dir}")
        return

    if args.retag:
        commands.retag(only_untagged=args.only_untagged)
        return

    if args.ingest:
        commands.ingest(
            commands.collect_documents(Path(args.target)),
            force=args.force,
            ocr=args.ocr or None,
            force_ocr=args.force_ocr,
        )
        return

    if args.ask or args.search or args.eval:
        chunks, vectors = commands.load_corpus()
        _run_query(args, chunks, vectors)
        return

    commands.preview(
        commands.collect_documents(Path(args.target)),
        show=args.show,
        save_md=args.save_md,
        save_chunks=args.save_chunks,
        embed=args.embed,
        ocr=args.ocr,
        force_ocr=args.force_ocr,
    )


if __name__ == "__main__":
    main()
