"""HTTP client gọi microservice vietsmart-chunk-tagger (gán nhãn đa nhãn).

Chi tiết: docs/rag-core/tagger.md
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import httpx

from rag_core.chunking.chunker import Chunk
from rag_core.config import Settings, get_settings

logger = logging.getLogger(__name__)

MAX_TAGGER_BATCH = 256
# Giới hạn của TagRequest phía vietsmart-chunk-tagger; cắt ngắn tại biên tránh HTTP 422.
_MAX_TEXT_CHARS = 20000
_MAX_META_CHARS = 500
_MAX_CHUNK_ID_CHARS = 200
_RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
_MAX_RETRIES = 2
_BACKOFF_S = 0.3


@dataclass(frozen=True, slots=True)
class TagSpec:
    id: str
    group: str
    name_vi: str


# Đồng bộ với taxonomy.yaml v0.3.0 của vietsmart-chunk-tagger để UI vẫn hiển thị tên tiếng Việt
# khi microservice tagger đang tắt.
DEFAULT_TAXONOMY: tuple[TagSpec, ...] = (
    TagSpec("phap_luat_hanh_chinh", "domain", "Pháp luật & Hành chính công"),
    TagSpec("tai_chinh_ngan_hang", "domain", "Tài chính, Ngân hàng & Đấu thầu"),
    TagSpec("dat_dai_xay_dung", "domain", "Đất đai, Nhà ở & Xây dựng"),
    TagSpec("y_te_suc_khoe", "domain", "Y tế & Sức khỏe"),
    TagSpec("giao_duc_dao_tao", "domain", "Giáo dục & Đào tạo"),
    TagSpec("cong_nghe_an_ninh_mang", "domain", "Công nghệ & An ninh mạng"),
    TagSpec("kinh_te_doanh_nghiep", "domain", "Kinh tế, Thương mại & Doanh nghiệp"),
    TagSpec("xa_hoi_tong_hop", "domain", "Văn hóa, Xã hội & Tổng hợp"),
    TagSpec("dinh_nghia_giai_thich", "function", "Định nghĩa & Giải thích phạm vi"),
    TagSpec("quy_dinh_nghia_vu", "function", "Quy định, Quyền & Nghĩa vụ"),
    TagSpec("thu_tuc_ho_so", "function", "Trình tự, Thủ tục & Hồ sơ"),
    TagSpec("che_tai_xu_phat", "function", "Chế tài, Thanh tra & Xử lý vi phạm"),
    TagSpec("hieu_luc_thi_hanh", "function", "Hiệu lực & Điều khoản thi hành"),
    TagSpec("bang_bieu_so_lieu", "function", "Bảng biểu, Định mức & Số liệu"),
)

TAXONOMY_BY_ID: dict[str, TagSpec] = {spec.id: spec for spec in DEFAULT_TAXONOMY}


class TaggerError(RuntimeError):
    """Không gọi được tagger-api hoặc dữ liệu trả về sai định dạng."""


class TaggerLike(Protocol):
    """Giao diện tối thiểu để inject tagger giả trong test."""

    def tag_batch(self, items: Sequence[dict[str, str]]) -> list[tuple[str, ...]]:
        """Trả danh sách nhãn theo đúng thứ tự items ({text, title, section_path, chunk_id})."""
        ...


class HttpTaggerClient:
    """Client httpx gọi POST /v1/tag/batch với chia lô <= 256 và retry lỗi tạm thời."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 15.0,
        batch_size: int = 64,
        max_retries: int = _MAX_RETRIES,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.batch_size = max(1, min(batch_size, MAX_TAGGER_BATCH))
        self.max_retries = max(0, max_retries)
        self._transport = transport

    def tag_batch(self, items: Sequence[dict[str, str]]) -> list[tuple[str, ...]]:
        if not items:
            return []
        trimmed = [
            {
                "text": item.get("text", "")[:_MAX_TEXT_CHARS],
                "title": item.get("title", "")[:_MAX_META_CHARS],
                "section_path": item.get("section_path", "")[:_MAX_META_CHARS],
                "chunk_id": item.get("chunk_id", "")[:_MAX_CHUNK_ID_CHARS],
            }
            for item in items
        ]
        results: list[tuple[str, ...]] = []
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            for start in range(0, len(trimmed), self.batch_size):
                batch = trimmed[start : start + self.batch_size]
                results.extend(self._post_batch(client, batch))
        return results

    def _post_batch(
        self,
        client: httpx.Client,
        batch: list[dict[str, str]],
    ) -> list[tuple[str, ...]]:
        url = f"{self.base_url}/v1/tag/batch"
        payload = {"chunks": batch, "batch_size": len(batch)}
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.post(url, json=payload)
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(_BACKOFF_S * (2**attempt))
                    continue
                raise TaggerError(f"Không gọi được tagger tại {url}: {exc}") from exc

            if response.status_code in _RETRY_STATUSES and attempt < self.max_retries:
                time.sleep(_BACKOFF_S * (2**attempt))
                continue
            if response.status_code >= 400:
                raise TaggerError(f"Tagger trả HTTP {response.status_code} tại {url}")
            return _parse_batch_response(response, expected=len(batch), url=url)

        raise TaggerError(f"Không gọi được tagger tại {url}: {last_err}") from last_err


def _parse_batch_response(
    response: httpx.Response, *, expected: int, url: str
) -> list[tuple[str, ...]]:
    try:
        data = response.json()
    except ValueError as exc:
        raise TaggerError(f"Phản hồi JSON không hợp lệ từ {url}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise TaggerError(f"Phản hồi từ {url} thiếu trường results")
    rows = data["results"]
    if len(rows) != expected:
        raise TaggerError(f"Tagger trả {len(rows)} kết quả cho {expected} chunk")
    parsed: list[tuple[str, ...]] = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("tags"), list):
            raise TaggerError(f"Phần tử kết quả từ {url} thiếu danh sách tags")
        parsed.append(tuple(str(tag) for tag in row["tags"]))
    return parsed


def get_tagger(settings: Settings | None = None) -> HttpTaggerClient | None:
    """Trả HttpTaggerClient nếu RAGCORE_TAGGER_URL được cấu hình, ngược lại None."""
    resolved = settings or get_settings()
    if not resolved.tagger_url:
        return None
    return HttpTaggerClient(
        resolved.tagger_url,
        timeout=resolved.tagger_timeout,
        batch_size=resolved.tagger_batch_size,
    )


def tag_chunks_safe(chunks: Sequence[Chunk], title: str, tagger: TaggerLike | None) -> list[Chunk]:
    """Gán nhãn cho chunk khi ingest; nếu tagger lỗi thì log cảnh báo và giữ tags rỗng."""
    if not chunks or tagger is None:
        return list(chunks)
    items = [
        {
            "text": chunk.text,
            "title": title,
            "section_path": chunk.section_path,
            "chunk_id": str(chunk.ordinal),
        }
        for chunk in chunks
    ]
    started = time.perf_counter()
    try:
        tag_lists = tagger.tag_batch(items)
    except TaggerError as exc:
        logger.warning("bỏ qua gán nhãn khi ingest: %s", exc)
        return list(chunks)
    if len(tag_lists) != len(chunks):
        logger.warning(
            "bỏ qua gán nhãn khi ingest: nhận %d kết quả cho %d chunk",
            len(tag_lists),
            len(chunks),
        )
        return list(chunks)
    logger.info(
        "tagger chunks=%d tagged=%d %.2fs",
        len(chunks),
        sum(1 for tags in tag_lists if tags),
        time.perf_counter() - started,
    )
    return [replace(chunk, tags=tags) for chunk, tags in zip(chunks, tag_lists, strict=True)]
