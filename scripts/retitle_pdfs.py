"""Đổi tên PDF theo tiêu đề trong sources.json rồi ingest lại để lấy title đúng.

Chạy:
    uv run python scripts/retitle_pdfs.py            # chỉ đổi tên + cập nhật manifest
    uv run python scripts/retitle_pdfs.py --reingest # + ingest lại (embed lại toàn bộ)
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "src" / "rag-core" / "eval" / "sources.json"
MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.json"


def _slug(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "-", title).strip()[:100]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Đổi tên PDF theo tiêu đề nguồn.")
    parser.add_argument("--reingest", action="store_true", help="ingest lại các file đã đổi tên")
    args = parser.parse_args()

    titles = {
        str(item["url"]): str(item["title"])
        for item in json.loads(SOURCES.read_text(encoding="utf-8"))
        if item.get("title")
    }
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    renamed: list[Path] = []
    changed = 0
    for entry in manifest:
        path = str(entry.get("path", ""))
        if not path.endswith(".pdf"):
            continue
        title = titles.get(str(entry.get("url", "")))
        if not title:
            continue
        entry["title"] = title
        old = ROOT / path
        new = old.parent / f"{_slug(title)}.pdf"
        if old != new:
            if new.exists():
                old.unlink()
            else:
                old.rename(new)
            changed += 1
        entry["path"] = str(new.relative_to(ROOT)).replace("\\", "/")
        renamed.append(new)

    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"đổi tên {changed} file, manifest cập nhật {len(renamed)} mục PDF")

    if not args.reingest:
        return
    from rag_core.commands import ingest

    ingest(renamed, force=True)


if __name__ == "__main__":
    main()
