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


def _bad(item: dict[str, object], drop_ids: dict[str, str]) -> bool:
    if str(item.get("id", "")) in drop_ids:
        return True
    question = str(item.get("question", ""))
    answer = str(item.get("answer_contains") or "")
    if looks_like_meta_question(question):
        return True
    if answer and _norm(answer) in _norm(question):
        return True
    answer_words = [word for word in re.findall(r"\w+", _norm(answer)) if len(word) > 1]
    if len(answer_words) >= 3:
        question_words = set(re.findall(r"\w+", _norm(question)))
        overlap = sum(1 for word in answer_words if word in question_words)
        if overlap / len(answer_words) >= 0.7:
            return True
    return bool(len(question) < 12 or len(question) > 250)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Lọc gold tự sinh.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--force", action="store_true", help="ghi đè file gốc")
    parser.add_argument("--drop-file", type=Path, help="JSON {id: lý do} câu đã duyệt bỏ tay")
    args = parser.parse_args()

    drop_ids: dict[str, str] = {}
    if args.drop_file:
        drop_ids = json.loads(args.drop_file.read_text(encoding="utf-8"))
    rows = json.loads(args.path.read_text(encoding="utf-8"))
    known = {str(row.get("id")) for row in rows}
    unknown = sorted(set(drop_ids) - known)
    if unknown:
        # chạy lại trên file đã lọc là bình thường: id đã bỏ từ trước
        print(f"bỏ qua id không còn trong gold: {', '.join(unknown)}", flush=True)
    kept = [row for row in rows if not _bad(row, drop_ids)]
    removed = [row for row in rows if _bad(row, drop_ids)]
    for row in removed:
        reason = drop_ids.get(str(row.get("id")), "heuristic")
        print(f"bỏ {row.get('id')} ({reason}): {row.get('question')}", flush=True)

    target = args.path if args.force else args.path.with_name(args.path.stem + "_clean.json")
    target.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"giữ {len(kept)}/{len(rows)} → {target}")


if __name__ == "__main__":
    main()
