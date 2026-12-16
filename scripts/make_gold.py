"""Sinh câu hỏi gold cho eval retrieval từ chunk đã ingest.

Chạy (cần Ollama + corpus đã ingest):
    uv run python scripts/make_gold.py --num 100 --out src/rag-core/eval/gold_v2.json
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from rag_core import llm
from rag_core.chunker import Chunk
from rag_core.config import get_settings
from rag_core.eval import looks_like_meta_question
from rag_core.store import Store

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "src" / "rag-core" / "eval" / "gold_v3.json"
MIN_CHARS = 250
MAX_CHARS = 1400

PROMPT = """Bạn tạo MỘT câu hỏi tra cứu tiếng Việt từ đoạn văn dưới đây.
Trả về đúng một JSON: {"question": "...", "answer": "..."}
Yêu cầu:
- Câu hỏi trả lời được chỉ bằng đoạn văn, tự nhiên như người dùng thật.
- "answer" là cụm ngắn ≤ 80 ký tự, xuất hiện NGUYÊN VĂN trong đoạn văn.
- Không chép nguyên tiêu đề mục; không hỏi "đoạn văn này nói gì".
ĐOẠN VĂN:
{text}"""

NEGATIVES_FILE = ROOT / "src" / "rag-core" / "eval" / "negatives.json"


def _load_negatives() -> list[dict[str, str]]:
    """Câu ngoài phạm vi do người soạn, kèm nhóm lỗi."""
    return json.loads(NEGATIVES_FILE.read_text(encoding="utf-8"))


def _normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def _next_id(rows: list[dict[str, object]], prefix: str, reserved: set[str]) -> str:
    # id đã bỏ vẫn phải giữ chỗ để gold_drop.json không trỏ nhầm câu mới
    used = {str(row.get("id")) for row in rows} | reserved
    nums = [int(item[1:]) for item in used if item.startswith(prefix) and item[1:].isdigit()]
    return f"{prefix}{max(nums, default=0) + 1:03d}"


def _question_hash(question: str) -> str:
    return hashlib.sha256(_normalize(question).encode("utf-8")).hexdigest()[:12]


def _parse_json(reply: str) -> dict[str, str] | None:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    question = str(data.get("question", "")).strip()
    answer = str(data.get("answer", "")).strip()
    if not question or not answer:
        return None
    return {"question": question, "answer": answer}


def _valid(item: dict[str, str], text: str) -> bool:
    question = item["question"]
    answer = item["answer"]
    if not 12 <= len(question) <= 250 or not 2 <= len(answer) <= 80:
        return False
    if looks_like_meta_question(question) or "căn cứ" in question.lower():
        return False
    if _normalize(answer) not in _normalize(text):
        return False
    return _normalize(answer) not in _normalize(question)


def _is_preamble(text: str) -> bool:
    """Chunk mở đầu văn bản luật ("Căn cứ ...") gần như không có nội dung hỏi được."""
    return text.lower().count("căn cứ") >= 3


def _evenly(items: list[Chunk], count: int) -> list[Chunk]:
    """Lấy trải đều trên cả tài liệu thay vì dồn vào các chunk đầu."""
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return items
    if count == 1:
        return [items[len(items) // 2]]
    return [items[round(index * (len(items) - 1) / (count - 1))] for index in range(count)]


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
    return title.startswith(_LEGAL_PREFIX) and " số " in title


def _sample_chunks(
    store: Store,
    per_doc: int,
    doc_query: str = "",
    page_min: int = 0,
    existing: list[dict[str, object]] | None = None,
    legal_only: bool = False,
) -> list[tuple[str, Chunk]]:
    chunks, _ = store.load_corpus()
    doc_counts: dict[str, int] = {}
    covered: set[tuple[str, int]] = set()
    for item in existing or []:
        if not item.get("answerable"):
            continue
        doc = str(item.get("expect_doc", ""))
        doc_counts[doc] = doc_counts.get(doc, 0) + 1
        for page in item.get("expect_pages", []) or []:
            covered.add((doc, int(page)))
    by_doc: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        if doc_query and doc_query.lower() not in chunk.document.lower():
            continue
        if legal_only and not _is_legal(chunk.document):
            continue
        # bỏ trang đầu để sinh câu cho phần chưa được test
        if page_min and chunk.page_from < page_min:
            continue
        if (chunk.document, chunk.page_from) in covered:
            continue
        if _is_preamble(chunk.text):
            continue
        if MIN_CHARS <= len(chunk.text) <= MAX_CHARS and chunk.verified:
            by_doc.setdefault(chunk.document, []).append(chunk)
    # tài liệu ít câu được ưu tiên để trải đều phạm vi
    ordered = sorted(by_doc.items(), key=lambda item: (doc_counts.get(item[0], 0), item[0]))
    sampled: list[tuple[str, Chunk]] = []
    for title, items in ordered:
        for chunk in _evenly(items, per_doc):
            sampled.append((title, chunk))
    return sampled


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Sinh gold questions từ chunk.")
    parser.add_argument("--num", type=int, default=100, help="số câu trả lời được")
    parser.add_argument("--per-doc", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true", help="giữ câu đã có trong file")
    parser.add_argument("--doc", default="", help="chỉ sinh từ tài liệu có tên chứa chuỗi này")
    parser.add_argument("--page-min", type=int, default=0, help="chỉ lấy chunk từ trang >= N")
    parser.add_argument("--legal", action="store_true", help="chỉ sinh từ văn bản pháp lý PDF")
    args = parser.parse_args()

    existing: list[dict[str, object]] = []
    seen: set[str] = set()
    if args.resume and args.out.exists():
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        seen = {str(item["question"]) for item in existing}

    settings = get_settings()
    store = Store(settings.db_path)
    try:
        samples = _sample_chunks(
            store,
            args.per_doc,
            args.doc,
            args.page_min,
            existing if args.resume else [],
            args.legal,
        )
    finally:
        store.close()
    if not samples:
        raise SystemExit("Corpus rỗng hoặc không có chunk phù hợp; chạy --ingest trước")

    rows = list(existing)
    reserved: set[str] = set()
    drop_file = args.out.parent / "gold_drop.json"
    if drop_file.exists():
        reserved = set(json.loads(drop_file.read_text(encoding="utf-8")))
    failures = 0
    for title, chunk in samples:
        if len(rows) >= args.num:
            break
        try:
            prompt = PROMPT.replace("{text}", chunk.text[:MAX_CHARS])
            reply = llm.chat([{"role": "user", "content": prompt}])
        except llm.LlmError as exc:
            failures += 1
            print(f"LLM lỗi: {exc}", flush=True)
            continue
        item = _parse_json(reply)
        if item is None or not _valid(item, chunk.text) or item["question"] in seen:
            failures += 1
            print(f"Bỏ câu không hợp lệ ({title})", flush=True)
            continue
        seen.add(item["question"])
        index = len(rows)
        rows.append(
            {
                "id": _next_id(rows, "g", reserved),
                "split": "test" if index % 10 < 3 else "dev",
                "domain": "auto",
                "difficulty": "auto",
                "question": item["question"],
                "expect_doc": title,
                "expect_sections": [chunk.section_path] if chunk.section_path else [],
                "expect_pages": [chunk.page_from],
                "answer_contains": item["answer"],
                "answerable": True,
            }
        )
        print(f"[{len(rows)}] {item['question']}  ->  {item['answer']}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # câu âm chia đều dev/test để đo abstain trên cả hai
    negatives = [item for item in _load_negatives() if item["question"] not in seen]
    for index, item in enumerate(negatives):
        seen.add(item["question"])
        rows.append(
            {
                "id": _next_id(rows, "u", reserved),
                "split": "test" if index % 2 else "dev",
                "domain": "ngoai-pham-vi",
                "difficulty": "unanswerable",
                "category": item.get("category", ""),
                "question": item["question"],
                "expect_doc": "",
                "expect_sections": [],
                "expect_pages": [],
                "answer_contains": None,
                "answerable": False,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Ghi {len(rows)} câu → {args.out} (lỗi/bỏ: {failures})")


if __name__ == "__main__":
    main()
