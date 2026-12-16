"""Gán domain/difficulty cho gold theo tài liệu nguồn và mẫu câu hỏi.

Chạy: uv run python scripts/annotate_gold.py src/rag-core/eval/gold_v2.json --force

Quy tắc domain: suy từ tên tài liệu (PDF pháp lý vs chủ đề Wikipedia).
Quy tắc difficulty: reason > date > number > fact, theo từ khoá trong câu hỏi.
"""

import argparse
import json
import re
import sys
from pathlib import Path

_LEGAL_PREFIX = (
    "Luật ",
    "Bộ luật ",
    "Nghị định ",
    "Nghị quyết ",
    "Thông tư ",
    "Quyết định ",
    "Văn bản hợp nhất ",
    "Pháp lệnh ",
    "Chỉ thị ",
)


def _is_legal(title: str) -> bool:
    """Văn bản pháp lý: tiêu đề có số hiệu + loại văn bản, hoặc QĐ-UBND cũ."""
    if re.match(r"^\d{4}-[A-ZĐ]+-UBND", title):
        return True
    return title.startswith(_LEGAL_PREFIX) and " số " in title


DOMAIN_RULES: list[tuple[str, str]] = [
    ("COVID", "wiki-y-te"),
    ("Giáo dục", "wiki-giao-duc"),
    ("Đại học", "wiki-giao-duc"),
    ("Giao thông", "wiki-giao-thong"),
    ("Nông nghiệp", "wiki-nong-nghiep"),
    ("Năng lượng", "wiki-nang-luong"),
    ("khí hậu", "wiki-moi-truong"),
    ("Thành phố Hồ Chí Minh", "wiki-dia-ly"),
]


def _domain(title: str) -> str:
    """Domain suy từ tên tài liệu; mặc định là công nghệ."""
    if _is_legal(title):
        return "pdf-phap-ly"
    for keyword, domain in DOMAIN_RULES:
        if keyword.lower() in title.lower():
            return domain
    return "wiki-cong-nghe"


def _difficulty(question: str) -> str:
    """Loại câu hỏi theo dạng câu trả lời cần tìm."""
    text = question.lower()
    if re.search(r"tại sao|vì sao|nguyên nhân|lý do|do đâu", text):
        return "reason"
    if re.search(r"năm nào|ngày nào|tháng nào|khi nào|bao giờ|thời gian", text):
        return "date"
    if re.search(r"bao nhiêu|bao lâu|phần trăm|tỉ lệ|tỷ lệ|\bkm\b|°c|mấy|số lượng", text):
        return "number"
    return "fact"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Gán nhãn domain/difficulty cho gold.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--force", action="store_true", help="ghi đè file gốc")
    args = parser.parse_args()

    rows = json.loads(args.path.read_text(encoding="utf-8"))
    for row in rows:
        if not row.get("answerable"):
            continue
        row["domain"] = _domain(str(row.get("expect_doc", "")))
        row["difficulty"] = _difficulty(str(row.get("question", "")))

    target = args.path if args.force else args.path.with_name(args.path.stem + "_labeled.json")
    target.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    domains: dict[str, int] = {}
    difficulties: dict[str, int] = {}
    for row in rows:
        if not row.get("answerable"):
            continue
        domains[row["domain"]] = domains.get(row["domain"], 0) + 1
        difficulties[row["difficulty"]] = difficulties.get(row["difficulty"], 0) + 1
    print("domain:", dict(sorted(domains.items())))
    print("difficulty:", dict(sorted(difficulties.items())))
    print(f"Ghi {len(rows)} câu → {target}")


if __name__ == "__main__":
    main()
