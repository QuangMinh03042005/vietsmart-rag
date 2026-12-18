"""Xuất chunk ra file để review nhanh và tái sử dụng ở bước index.

Chi tiết: docs/rag-core/chunker.md mục 6.
"""

import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from rag_core.chunking.chunker import Chunk

SUMMARY_NAME = "_summary.json"
_FENCE = "```"


@dataclass(frozen=True, slots=True)
class DocSummary:
    document: str
    pages: int
    chunks: int
    sections: int
    chars_avg: int
    chars_max: int


def _safe_name(name: str) -> str:
    """Đổi tên tài liệu thành tên file an toàn (giữ dấu tiếng Việt)."""
    cleaned = "".join(char if char.isalnum() or char in " ._-()[]" else "_" for char in name)
    return cleaned.strip() or "document"


def _fence_for(text: str) -> str:
    """Chọn hàng rào dài hơn nội dung để chèn code block an toàn."""
    fence = _FENCE
    while fence in text:
        fence += "`"
    return fence


def summarize(document: str, page_count: int, chunks: list[Chunk]) -> DocSummary:
    sizes = [len(chunk.text) for chunk in chunks]
    return DocSummary(
        document=document,
        pages=page_count,
        chunks=len(chunks),
        sections=len({chunk.section_path for chunk in chunks}),
        chars_avg=int(statistics.mean(sizes)) if sizes else 0,
        chars_max=max(sizes, default=0),
    )


def _render_markdown(document: str, chunks: list[Chunk]) -> str:
    lines = [f"# {document} - {len(chunks)} chunk", ""]
    for chunk in chunks:
        fence = _fence_for(chunk.text)
        size = len(chunk.text)
        header = f"## [#{chunk.ordinal}] tr.{chunk.page_from}-{chunk.page_to} · {size} ký tự"
        lines.extend(
            [
                header,
                "",
                f"section: {chunk.section_path}",
                "",
                fence + "text",
                chunk.text,
                fence,
                "",
            ]
        )
    return "\n".join(lines)


def write_chunks(document: str, chunks: list[Chunk], out_dir: Path) -> tuple[Path, Path]:
    """Ghi 1 tài liệu thành JSON (máy đọc) và Markdown (người đọc)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_name(document)
    json_path = out_dir / f"{stem}.chunks.json"
    md_path = out_dir / f"{stem}.chunks.md"
    payload = [
        {
            "document": document,
            "ordinal": chunk.ordinal,
            "page_from": chunk.page_from,
            "page_to": chunk.page_to,
            "section": chunk.section_path,
            "chars": len(chunk.text),
            "text": chunk.text,
        }
        for chunk in chunks
    ]
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(document, chunks), encoding="utf-8")
    return json_path, md_path


def write_summary(summaries: list[DocSummary], out_dir: Path) -> Path:
    """Ghi bảng tổng hợp số chunk của mọi tài liệu đã xuất."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SUMMARY_NAME
    payload = [asdict(summary) for summary in summaries]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
