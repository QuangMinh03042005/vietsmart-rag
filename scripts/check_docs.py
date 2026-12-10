"""Kiểm tra quy ước markdown cho docs và AGENTS.md.

Chạy từ root repo: uv run python scripts/check_docs.py
"""

import re
import sys
from pathlib import Path

FENCE = "```"
MAX_LINE = 100

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [
    ROOT / "AGENTS.md",
    ROOT / "README.md",
    ROOT / "CHANGELOG.md",
    *sorted((ROOT / "docs").rglob("*.md")),
]

_TABLE_SEPARATOR_RE = re.compile(r"^\|\s*:?-{3,}")


def _check_file(path: Path) -> list[str]:
    """Trả danh sách lỗi định dạng của một file markdown."""
    lines = path.read_text(encoding="utf-8").splitlines()
    problems: list[str] = []
    in_fence = False
    h1_count = 0
    for index, line in enumerate(lines):
        where = f"{path.relative_to(ROOT)}:{index + 1}"
        if line.strip().startswith(FENCE):
            language = line.strip()[3:].strip()
            if not in_fence and not language:
                problems.append(f"{where} code fence thiếu ngôn ngữ")
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.startswith("# "):
            h1_count += 1
        if line.rstrip() != line:
            problems.append(f"{where} có khoảng trắng cuối dòng")
        if len(line) > MAX_LINE and not line.startswith("|"):
            problems.append(f"{where} dài {len(line)} ký tự (tối đa {MAX_LINE})")
        if "\t" in line:
            problems.append(f"{where} có tab")
        is_table_start = line.startswith("|") and (
            index == 0 or not lines[index - 1].startswith("|")
        )
        if is_table_start:
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if not _TABLE_SEPARATOR_RE.match(following):
                problems.append(f"{where} bảng thiếu dòng {'| --- |'}")
    if in_fence:
        problems.append(f"{path.relative_to(ROOT)} có code fence chưa đóng")
    if h1_count != 1:
        problems.append(f"{path.relative_to(ROOT)} có {h1_count} heading H1 (cần đúng 1)")
    return problems


def main() -> int:
    """In toàn bộ lỗi markdown và trả mã thoát."""
    # console Windows mặc định cp1252 -> ép UTF-8 để in tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    problems = [problem for path in TARGETS for problem in _check_file(path)]
    if problems:
        print("\n".join(problems))
        return 1
    print(f"OK: {len(TARGETS)} file markdown đạt quy ước")
    return 0


if __name__ == "__main__":
    sys.exit(main())
