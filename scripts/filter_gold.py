"""Lọc câu hỏi tự sinh rác (meta-wiki, tautology) khỏi file gold.

Chạy: uv run python scripts/filter_gold.py src/rag-core/eval/gold_v2.json
"""

import argparse
import json
import re
import sys
from pathlib import Path

from rag_core.eval import looks_like_meta_question


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _bad(item: dict[str, object]) -> bool:
    question = str(item.get("question", ""))
    answer = str(item.get("answer_contains") or "")
    if looks_like_meta_question(question):
        return True
    if answer and _norm(answer) in _norm(question):
        return True
    return bool(len(question) < 12 or len(question) > 250)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Lọc gold tự sinh.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--force", action="store_true", help="ghi đè file gốc")
    args = parser.parse_args()

    rows = json.loads(args.path.read_text(encoding="utf-8"))
    kept = [row for row in rows if not _bad(row)]
    removed = [row for row in rows if _bad(row)]
    for row in removed:
        print(f"bỏ {row.get('id')}: {row.get('question')}", flush=True)

    target = args.path if args.force else args.path.with_name(args.path.stem + "_clean.json")
    target.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"giữ {len(kept)}/{len(rows)} → {target}")


if __name__ == "__main__":
    main()
