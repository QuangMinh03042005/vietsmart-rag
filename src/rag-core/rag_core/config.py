"""Cấu hình service qua biến môi trường, không cần thư viện ngoài.

Bảng biến và mặc định: docs/rag-core/index.md mục 4.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "rag-core"


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path
    md_dir: Path
    pdf_dir: Path
    chunks_dir: Path
    embedding_cache: Path
    db_path: Path
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout: float
    llm_temperature: float
    llm_max_retries: int
    llm_max_tokens: int | None
    answer_min_dense: float
    answer_min_rerank: float | None
    max_context_chars: int
    api_key: str
    max_upload_mb: int
    ocr_engine: str
    ocr_dpi: int
    ocr_min_page_chars: int
    ocr_max_pages: int
    ocr_min_confidence: float
    keep_page_images: bool
    pages_dir: Path
    llama_server: str
    background_ingest: bool
    log_level: str
    log_json: bool
    log_file: str
    embed_model: str
    embed_device: str
    embed_batch_size: int
    rerank_model: str
    rerank_top_n: int
    tagger_url: str
    tagger_timeout: float
    tagger_batch_size: int
    max_chunk_chars: int
    chunk_overlap_chars: int
    min_chunk_chars: int


def _load_dotenv() -> None:
    """Nạp .env ở root repo (KEY=VALUE); biến môi trường đã set được ưu tiên."""
    path = REPO_ROOT / ".env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("RAGCORE_") and key not in os.environ:
            os.environ[key] = value.strip().strip('"').strip("'")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} phải là số nguyên, nhận được: {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} phải là số thực, nhận được: {raw!r}") from exc


def _env_int_optional(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} phải là số nguyên, nhận được: {raw!r}") from exc


def _env_float_optional(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} phải là số thực, nhận được: {raw!r}") from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Đọc cấu hình một lần cho toàn process."""
    _load_dotenv()
    data_dir = Path(_env_str("RAGCORE_DATA_DIR", str(DEFAULT_DATA_DIR)))
    return Settings(
        data_dir=data_dir,
        md_dir=data_dir / "md",
        pdf_dir=data_dir / "pdfs",
        chunks_dir=data_dir / "chunks",
        embedding_cache=data_dir / "embeddings.npz",
        db_path=data_dir / "rag.db",
        llm_base_url=_env_str("RAGCORE_LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=_env_str("RAGCORE_LLM_API_KEY", ""),
        llm_model=_env_str("RAGCORE_LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M"),
        llm_timeout=_env_float("RAGCORE_LLM_TIMEOUT", 120.0),
        llm_temperature=_env_float("RAGCORE_LLM_TEMPERATURE", 0.1),
        llm_max_retries=_env_int("RAGCORE_LLM_MAX_RETRIES", 2),
        llm_max_tokens=_env_int_optional("RAGCORE_LLM_MAX_TOKENS"),
        answer_min_dense=_env_float("RAGCORE_ANSWER_MIN_DENSE", 0.5),
        answer_min_rerank=_env_float_optional("RAGCORE_ANSWER_MIN_RERANK"),
        max_context_chars=_env_int("RAGCORE_MAX_CONTEXT_CHARS", 6000),
        api_key=_env_str("RAGCORE_API_KEY", ""),
        max_upload_mb=_env_int("RAGCORE_MAX_UPLOAD_MB", 50),
        ocr_engine=_env_str("RAGCORE_OCR_ENGINE", "none"),
        ocr_dpi=_env_int("RAGCORE_OCR_DPI", 200),
        ocr_min_page_chars=_env_int("RAGCORE_OCR_MIN_PAGE_CHARS", 200),
        ocr_max_pages=_env_int("RAGCORE_OCR_MAX_PAGES", 200),
        ocr_min_confidence=_env_float("RAGCORE_OCR_MIN_CONFIDENCE", 0.75),
        keep_page_images=_env_flag("RAGCORE_KEEP_PAGE_IMAGES", True),
        pages_dir=data_dir / "pages",
        llama_server=_env_str("RAGCORE_LLAMA_SERVER", ""),
        background_ingest=_env_flag("RAGCORE_BACKGROUND_INGEST", False),
        log_level=_env_str("RAGCORE_LOG_LEVEL", "INFO"),
        log_json=_env_flag("RAGCORE_LOG_JSON", False),
        log_file=_env_str("RAGCORE_LOG_FILE", str(data_dir / "logs" / "rag-core.log")),
        embed_model=_env_str("RAGCORE_EMBED_MODEL", "BAAI/bge-m3"),
        embed_device=_env_str("RAGCORE_EMBED_DEVICE", "cpu"),
        embed_batch_size=_env_int("RAGCORE_EMBED_BATCH", 16),
        rerank_model=_env_str("RAGCORE_RERANK_MODEL", ""),
        rerank_top_n=_env_int("RAGCORE_RERANK_TOP_N", 20),
        tagger_url=_env_str("RAGCORE_TAGGER_URL", ""),
        tagger_timeout=_env_float("RAGCORE_TAGGER_TIMEOUT", 15.0),
        tagger_batch_size=_env_int("RAGCORE_TAGGER_BATCH", 64),
        max_chunk_chars=_env_int("RAGCORE_MAX_CHUNK_CHARS", 1200),
        chunk_overlap_chars=_env_int("RAGCORE_CHUNK_OVERLAP", 150),
        min_chunk_chars=_env_int("RAGCORE_MIN_CHUNK_CHARS", 30),
    )
