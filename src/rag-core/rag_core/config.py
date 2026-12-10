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
    answer_min_dense: float
    max_context_chars: int
    embed_model: str
    embed_device: str
    embed_batch_size: int
    max_chunk_chars: int
    chunk_overlap_chars: int
    min_chunk_chars: int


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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Đọc cấu hình một lần cho toàn process."""
    data_dir = Path(os.getenv("RAGCORE_DATA_DIR", str(DEFAULT_DATA_DIR)))
    return Settings(
        data_dir=data_dir,
        md_dir=data_dir / "md",
        pdf_dir=data_dir / "pdfs",
        chunks_dir=data_dir / "chunks",
        embedding_cache=data_dir / "embeddings.npz",
        db_path=data_dir / "rag.db",
        llm_base_url=os.getenv("RAGCORE_LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_api_key=os.getenv("RAGCORE_LLM_API_KEY", ""),
        llm_model=os.getenv("RAGCORE_LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M"),
        llm_timeout=_env_float("RAGCORE_LLM_TIMEOUT", 60.0),
        llm_temperature=_env_float("RAGCORE_LLM_TEMPERATURE", 0.1),
        answer_min_dense=_env_float("RAGCORE_ANSWER_MIN_DENSE", 0.5),
        max_context_chars=_env_int("RAGCORE_MAX_CONTEXT_CHARS", 6000),
        embed_model=os.getenv("RAGCORE_EMBED_MODEL", "BAAI/bge-m3"),
        embed_device=os.getenv("RAGCORE_EMBED_DEVICE", "cpu"),
        embed_batch_size=_env_int("RAGCORE_EMBED_BATCH", 16),
        max_chunk_chars=_env_int("RAGCORE_MAX_CHUNK_CHARS", 1200),
        chunk_overlap_chars=_env_int("RAGCORE_CHUNK_OVERLAP", 150),
        min_chunk_chars=_env_int("RAGCORE_MIN_CHUNK_CHARS", 30),
    )
