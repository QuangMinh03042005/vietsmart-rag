"""Đánh giá retrieval bằng bộ câu hỏi có đáp án viết tay.

Chi tiết định nghĩa metric và bộ câu hỏi: docs/rag-core/eval.md
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from rag_core.search.index import BM25_WEIGHT, DENSE_WEIGHT, ChunkIndex, SearchHit
from rag_core.search.reranker import search_with_rerank

if TYPE_CHECKING:
    from rag_core.search.embedder import EmbedderLike
    from rag_core.search.reranker import RerankerLike


@dataclass(frozen=True, slots=True)
class Question:
    id: str
    question: str
    expect_doc: str
    answerable: bool = True
    expect_sections: tuple[str, ...] = ()
    expect_pages: tuple[int, ...] = ()
    answer_contains: str | None = None
    split: str = "dev"
    domain: str = ""
    difficulty: str = ""
    category: str = ""


@dataclass(frozen=True, slots=True)
class QuestionResult:
    question: Question
    rank: int | None
    top_doc: str
    top_section: str
    top_dense: float
    weak_match: bool
    answer_hit: bool | None = None
    top2_dense: float = 0.0
    top_rerank: float | None = None

    @property
    def margin(self) -> float:
        """Chênh lệch dense giữa hit 1 và hit 2."""
        return self.top_dense - self.top2_dense


@dataclass(frozen=True, slots=True)
class EvalReport:
    results: tuple[QuestionResult, ...]
    top_k: int
    dense_weight: float
    bm25_weight: float

    def _answerable(self) -> list[QuestionResult]:
        return [result for result in self.results if result.question.answerable]

    def recall_at(self, k: int) -> float:
        """Tỉ lệ câu trả lời được có chunk đúng trong top k."""
        items = self._answerable()
        if not items:
            return 0.0
        found = sum(1 for item in items if item.rank is not None and item.rank <= k)
        return found / len(items)

    def mrr(self) -> float:
        """Mean Reciprocal Rank của hit đúng đầu tiên."""
        items = self._answerable()
        if not items:
            return 0.0
        return sum(1.0 / item.rank for item in items if item.rank) / len(items)

    def citation_precision(self) -> float:
        """Tỉ lệ câu có đáp án nằm trong chunk top-k (dùng answer_contains)."""
        items = [
            result
            for result in self._answerable()
            if result.question.answer_contains and result.answer_hit is not None
        ]
        if not items:
            return 0.0
        return sum(1.0 for item in items if item.answer_hit) / len(items)

    def abstain_rate(self) -> float:
        """Tỉ lệ câu ngoài phạm vi bị đánh dấu weak_match (abstain recall)."""
        items = [result for result in self.results if not result.question.answerable]
        if not items:
            return 0.0
        return sum(1.0 for item in items if item.weak_match) / len(items)

    def false_abstain_rate(self) -> float:
        """Tỉ lệ câu trả lời được bị đánh dấu weak_match (abstain nhầm)."""
        items = self._answerable()
        if not items:
            return 0.0
        return sum(1.0 for item in items if item.weak_match) / len(items)

    def abstain_by_category(self) -> dict[str, tuple[int, int]]:
        """(số câu bị chặn, tổng số) theo nhóm câu âm."""
        counts: dict[str, list[int]] = {}
        for result in self.results:
            if result.question.answerable:
                continue
            key = result.question.category or "khac"
            bucket = counts.setdefault(key, [0, 0])
            bucket[0] += int(result.weak_match)
            bucket[1] += 1
        return {key: (value[0], value[1]) for key, value in sorted(counts.items())}

    def misses(self) -> list[QuestionResult]:
        """Câu trả lời được nhưng không có chunk đúng trong top_k."""
        return [item for item in self._answerable() if item.rank is None]


_META_PHRASES = (
    "bài viết này",
    "chú thích nguồn gốc",
    "liên kết ngoài",
    "đoạn văn",
    "tài liệu này",
    "văn bản này",
    "trang web",
    "hình ảnh này",
    "kiểm chứng thông tin",
)


def looks_like_meta_question(question: str) -> bool:
    """Câu hỏi tự sinh về bản thân bài viết/nguồn, không phải nội dung cần tra."""
    lowered = question.lower()
    return any(phrase in lowered for phrase in _META_PHRASES)


def load_questions(path: Path) -> list[Question]:
    """Đọc và validate bộ câu hỏi, báo lỗi rõ khi JSON sai."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path.name}: nội dung phải là mảng JSON")
    questions: list[Question] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}: phần tử {index} phải là object")
        data = cast(dict[str, Any], item)
        try:
            question = Question(
                id=str(data["id"]),
                question=str(data["question"]),
                expect_doc=str(data.get("expect_doc", "")),
                answerable=bool(data.get("answerable", True)),
                expect_sections=tuple(str(value) for value in data.get("expect_sections", [])),
                expect_pages=tuple(int(value) for value in data.get("expect_pages", [])),
                answer_contains=(
                    str(data["answer_contains"]) if data.get("answer_contains") else None
                ),
                split=str(data.get("split", "dev")),
                domain=str(data.get("domain", "")),
                difficulty=str(data.get("difficulty", "")),
                category=str(data.get("category", "")),
            )
        except KeyError as exc:
            raise ValueError(f"{path.name}: câu {index} thiếu trường {exc}") from exc
        if question.id in seen:
            raise ValueError(f"{path.name}: trùng id {question.id}")
        seen.add(question.id)
        questions.append(question)
    return questions


def is_relevant(hit: SearchHit, question: Question) -> bool:
    """Hit đúng khi cùng tài liệu và khớp Điều hoặc khoảng trang kỳ vọng."""
    chunk = hit.chunk
    if chunk.document != question.expect_doc:
        return False
    if question.expect_sections:
        return any(section in chunk.section_path for section in question.expect_sections)
    if question.expect_pages:
        return any(chunk.page_from <= page <= chunk.page_to for page in question.expect_pages)
    return True


def evaluate(
    index: ChunkIndex,
    embedder: "EmbedderLike",
    questions: list[Question],
    *,
    top_k: int = 10,
    dense_weight: float = DENSE_WEIGHT,
    bm25_weight: float = BM25_WEIGHT,
    reranker: "RerankerLike | None" = None,
) -> EvalReport:
    """Chạy toàn bộ câu hỏi và trả báo cáo."""
    results: list[QuestionResult] = []
    for question in questions:
        vector = embedder.embed([question.question])[0]
        hits = search_with_rerank(
            index,
            question.question,
            vector,
            top_k=top_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            reranker=reranker,
        )
        rank = None
        if question.answerable:
            rank = next((hit.rank for hit in hits if is_relevant(hit, question)), None)
        top = hits[0] if hits else None
        evidence_dense = max((hit.score_dense for hit in hits), default=0.0)
        top_dense = evidence_dense if reranker is not None else (top.score_dense if top else 0.0)
        top2_dense = hits[1].score_dense if len(hits) > 1 else 0.0
        answer_hit: bool | None = None
        needle = (question.answer_contains or "").strip().lower()
        if question.answerable and needle:
            answer_hit = any(needle in " ".join(hit.chunk.text.split()).lower() for hit in hits)
        results.append(
            QuestionResult(
                question=question,
                rank=rank,
                top_doc=top.chunk.document if top else "",
                top_section=top.chunk.section_path if top else "",
                top_dense=top_dense,
                weak_match=top.weak_match if top else True,
                answer_hit=answer_hit,
                top2_dense=top2_dense,
                top_rerank=top.score_rerank if top else None,
            )
        )
    return EvalReport(tuple(results), top_k, dense_weight, bm25_weight)


def format_report(report: EvalReport) -> str:
    """Bảng kết quả từng câu + dòng tổng kết."""
    header = f"top_k={report.top_k} dense={report.dense_weight} bm25={report.bm25_weight}"
    lines = [header, "", f"{'id':<4} {'rank':>4} {'weak':>5}  câu hỏi"]
    for item in report.results:
        rank = "-" if item.rank is None else str(item.rank)
        weak = "yes" if item.weak_match else "no"
        lines.append(f"{item.question.id:<4} {rank:>4} {weak:>5}  {item.question.question}")
    lines.extend(
        [
            "",
            f"Recall@1={report.recall_at(1):.2f}  Recall@5={report.recall_at(5):.2f}  "
            f"Recall@10={report.recall_at(10):.2f}  MRR={report.mrr():.3f}  "
            f"abstain={report.abstain_rate():.2f}  "
            f"citation_hit={report.citation_precision():.2f}",
        ]
    )
    misses = report.misses()
    if misses:
        lines.append("Không tìm thấy: " + ", ".join(item.question.id for item in misses))
    return "\n".join(lines)


def save_report(report: EvalReport, path: Path) -> None:
    """Ghi báo cáo JSON để so sánh giữa các lần chạy."""
    payload = {
        "top_k": report.top_k,
        "dense_weight": report.dense_weight,
        "bm25_weight": report.bm25_weight,
        "metrics": {
            "recall_at_1": report.recall_at(1),
            "recall_at_5": report.recall_at(5),
            "recall_at_10": report.recall_at(10),
            "mrr": report.mrr(),
            "abstain_rate": report.abstain_rate(),
            "false_abstain_rate": report.false_abstain_rate(),
            "citation_hit": report.citation_precision(),
        },
        "results": [
            {
                "id": item.question.id,
                "question": item.question.question,
                "answerable": item.question.answerable,
                "rank": item.rank,
                "top_doc": item.top_doc,
                "top_section": item.top_section,
                "top_dense": round(item.top_dense, 4),
                "margin": round(item.margin, 4),
                "top_rerank": (round(item.top_rerank, 4) if item.top_rerank is not None else None),
                "category": item.question.category,
                "weak_match": item.weak_match,
                "answer_hit": item.answer_hit,
            }
            for item in report.results
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
