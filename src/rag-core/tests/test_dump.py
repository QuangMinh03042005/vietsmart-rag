"""Test xuất chunk ra file để review."""

import json
from pathlib import Path

from rag_core.chunking.chunker import Chunk
from rag_core.chunking.dump import summarize, write_chunks, write_summary


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            ordinal=0,
            text="Điều 1. Phạm vi điều chỉnh\nQuy chế này quy định về bảo vệ bí mật.",
            page_from=1,
            page_to=1,
            section_path="Chương I > Điều 1. Phạm vi điều chỉnh",
        ),
        Chunk(
            ordinal=1,
            text="Điều 2. Đối tượng điều chỉnh\nÁp dụng cho các cơ quan, đơn vị.",
            page_from=1,
            page_to=2,
            section_path="Chương I > Điều 2. Đối tượng điều chỉnh",
        ),
    ]


def test_write_chunks_creates_json_and_markdown(tmp_path: Path) -> None:
    json_path, md_path = write_chunks("Quy chế 6656", _sample_chunks(), tmp_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert [item["ordinal"] for item in payload] == [0, 1]
    assert payload[1]["section"] == "Chương I > Điều 2. Đối tượng điều chỉnh"
    assert payload[1]["page_to"] == 2
    assert payload[0]["text"].startswith("Điều 1.")

    markdown = md_path.read_text(encoding="utf-8")
    assert "# Quy chế 6656 - 2 chunk" in markdown
    assert "tr.1-2" in markdown
    assert "Điều 2. Đối tượng điều chỉnh" in markdown


def test_write_chunks_sanitizes_file_name(tmp_path: Path) -> None:
    json_path, _ = write_chunks("QĐ 6656/2026: bản chính", _sample_chunks(), tmp_path)
    assert "/" not in json_path.name
    assert ":" not in json_path.name


def test_write_summary_contains_counts(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    summary = summarize("Quy chế 6656", 5, chunks)
    assert (summary.pages, summary.chunks, summary.sections) == (5, 2, 2)
    assert summary.chars_max == max(len(chunk.text) for chunk in chunks)

    path = write_summary([summary], tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload[0]["document"] == "Quy chế 6656"
    assert payload[0]["chunks"] == 2
