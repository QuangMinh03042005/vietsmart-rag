"""Cache vector theo hash nội dung để đổi truy vấn không phải embed lại.

Chi tiết: docs/rag-core/search.md mục 5.
"""

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rag_core.search.embedder import EmbedderLike

logger = logging.getLogger(__name__)


def text_key(text: str) -> str:
    """Khoá cache ngắn nhưng đủ phân biệt nội dung chunk."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _load(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            return {
                str(key): vector for key, vector in zip(data["keys"], data["vectors"], strict=True)
            }
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("Bỏ qua cache vector hỏng %s: %s", path, exc)
        return {}


def _save(path: Path, stored: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(list(stored), dtype=np.str_)
    vectors = np.stack(list(stored.values())) if stored else np.zeros((0, 0), dtype=np.float32)
    np.savez(path, keys=keys, vectors=vectors)


def load_or_embed(texts: list[str], path: Path, embedder: "EmbedderLike") -> np.ndarray:
    """Trả vector theo đúng thứ tự texts, chỉ embed phần chưa có trong cache."""
    keys = [text_key(text) for text in texts]
    stored = _load(path)
    if stored and any(vector.shape[0] != embedder.dimension for vector in stored.values()):
        logger.warning("Cache vector lệch chiều so với model, bỏ và embed lại toàn bộ")
        stored = {}
    missing = [(key, text) for key, text in zip(keys, texts, strict=True) if key not in stored]
    if missing:
        logger.info("Embed %d/%d text mới", len(missing), len(texts))
        vectors = embedder.embed([text for _, text in missing])
        for (key, _), vector in zip(missing, vectors, strict=True):
            stored[key] = vector
        _save(path, stored)
    if not keys:
        return np.zeros((0, embedder.dimension), dtype=np.float32)
    return np.stack([stored[key] for key in keys]).astype(np.float32, copy=False)
