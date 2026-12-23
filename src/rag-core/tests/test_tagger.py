"""Test HTTP tagger client, fail-open khi ingest và backfill retag_store."""

import json
from collections.abc import Sequence
from pathlib import Path

import httpx
import numpy as np

from rag_core.chunking.chunker import Chunk
from rag_core.search.tagger import HttpTaggerClient, TaggerError, tag_chunks_safe
from rag_core.storage.models import NewDocument
from rag_core.storage.retag import retag_store
from rag_core.storage.store import Store


class _FakeTagger:
    def __init__(self, mapping: dict[str, tuple[str, ...]]) -> None:
        self.mapping = mapping
        self.calls = 0

    def tag_batch(self, items: Sequence[dict[str, str]]) -> list[tuple[str, ...]]:
        self.calls += 1
        return [self.mapping.get(item["text"], ()) for item in items]


class _FailingTagger:
    def tag_batch(self, items: Sequence[dict[str, str]]) -> list[tuple[str, ...]]:
        raise TaggerError("tagger sập")


def test_http_tagger_client_splits_batches_and_retries() -> None:
    attempts = 0
    seen_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"detail": "bận"})
        body = json.loads(request.content.decode("utf-8"))
        seen_sizes.append(len(body["chunks"]))
        assert all(len(c["section_path"]) <= 500 for c in body["chunks"])
        return httpx.Response(
            200,
            json={
                "count": len(body["chunks"]),
                "model_version": "0.5.1",
                "results": [{"tags": ["phap_luat_hanh_chinh"]} for _ in body["chunks"]],
            },
        )

    client = HttpTaggerClient(
        "http://tagger.local",
        batch_size=2,
        max_retries=2,
        transport=httpx.MockTransport(handler),
    )
    items = [
        {"text": f"t{i}", "title": "d", "section_path": "s" * 600, "chunk_id": str(i)}
        for i in range(3)
    ]
    result = client.tag_batch(items)

    assert attempts == 3  # 1 lần 503 + 2 lần thành công (batch 2 và batch 1)
    assert seen_sizes == [2, 1]
    assert result == [("phap_luat_hanh_chinh",)] * 3


def test_tag_chunks_safe_keeps_empty_tags_when_tagger_fails() -> None:
    chunk = Chunk(ordinal=0, text="Nội dung", page_from=1, page_to=1, section_path="Điều 1")
    out = tag_chunks_safe([chunk], "Tài liệu", _FailingTagger())
    assert len(out) == 1
    assert out[0].tags == ()


def test_retag_store_updates_chunks_and_supports_only_untagged(tmp_path: Path) -> None:
    db_path = tmp_path / "rag.db"
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    chunks = [
        Chunk(0, "Phạt tiền hành chính", 1, 1, "Điều 1", tags=("che_tai_xu_phat",)),
        Chunk(1, "Hồ sơ đề nghị cấp phép", 1, 1, "Điều 2", tags=()),
    ]
    with Store(db_path) as store:
        doc_id = store.add_document(
            NewDocument("sha-retag", "a.pdf", "Nghị định", 1, 100),
            chunks,
            vectors,
            embedding_model="fake",
        )
        fake = _FakeTagger(
            {
                "Phạt tiền hành chính": ("phap_luat_hanh_chinh", "che_tai_xu_phat"),
                "Hồ sơ đề nghị cấp phép": ("phap_luat_hanh_chinh", "thu_tuc_ho_so"),
            }
        )
        stats_only = retag_store(store, fake, batch_size=10, only_untagged=True)
        assert stats_only.total_chunks == 1
        assert stats_only.updated_chunks == 1
        loaded = store.list_chunks(doc_id)
        assert loaded[0].tags == ("che_tai_xu_phat",)
        assert loaded[1].tags == ("phap_luat_hanh_chinh", "thu_tuc_ho_so")

        stats_all = retag_store(store, fake, batch_size=10, only_untagged=False)
        assert stats_all.total_chunks == 2
        assert stats_all.tagged_chunks == 2
        assert store.list_chunks(doc_id)[0].tags == ("phap_luat_hanh_chinh", "che_tai_xu_phat")
