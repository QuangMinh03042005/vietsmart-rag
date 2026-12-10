"""Wrapper bge-m3 qua sentence-transformers: batch, chuẩn hoá vector.

Chi tiết model và chi phí: docs/rag-core/embedder.md
"""

import logging
from functools import lru_cache
from typing import Protocol

import numpy as np
from sentence_transformers import SentenceTransformer

from rag_core.config import get_settings

logger = logging.getLogger(__name__)


class EmbedderLike(Protocol):
    """Hợp đồng tối thiểu để test/đổi backend mà không cần class Embedder."""

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


class Embedder:
    """Nạp model một lần, embed theo batch, vector đã chuẩn hoá L2."""

    def __init__(self, model_name: str, device: str, batch_size: int) -> None:
        self.model_name = model_name
        self._batch_size = batch_size
        self._model = SentenceTransformer(model_name, device=device)

    @property
    def dimension(self) -> int:
        # sentence-transformers 6.x đổi tên method; giữ fallback cho model/bản cũ
        getter = getattr(self._model, "get_embedding_dimension", None)
        if getter is None:
            getter = self._model.get_sentence_embedding_dimension
        value = getter()
        if value is None:
            raise ValueError("Model không báo được số chiều embedding")
        return int(value)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Trả ma trận float32 shape (n, dim), cosine = dot product."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Singleton lười: chỉ nạp model khi thực sự cần embed."""
    settings = get_settings()
    logger.info("Nạp model %s (device=%s)", settings.embed_model, settings.embed_device)
    return Embedder(settings.embed_model, settings.embed_device, settings.embed_batch_size)
