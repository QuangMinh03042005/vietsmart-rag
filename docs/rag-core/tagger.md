# search/tagger.py + storage/retag.py — gán nhãn đa nhãn

## 1. Vai trò & kiến trúc

Tích hợp microservice
[`vietsmart-chunk-tagger`](https://github.com/QuangMinh03042005/vietsmart-chunk-tagger) (`v1.0.0`,
model `v0.5.1` BiGRU-Attention ONNX/PyTorch, **14 nhãn**: 8 `domain` + 6 `function`) qua HTTP (**0
dependency Python mới**).

- **Cấu hình**: `RAGCORE_TAGGER_URL` (rỗng = tắt; vd. `http://127.0.0.1:8002`),
  `RAGCORE_TAGGER_TIMEOUT=15`, `RAGCORE_TAGGER_BATCH=64` (tối đa 256/request).
- **Chịu lỗi**: `ingest_file()` **fail-open** (tagger lỗi → log warning, lưu `tags = ()` để không
  chặn upload); `rag-core --retag` và `POST /v1/tags/retag` **fail-fast**.
- **Lưu trữ**: SQLite schema v3 thêm cột `chunks.tags_json TEXT NOT NULL DEFAULT '[]'` (giữ nguyên
  `PIPELINE_VERSION`, không cần re-embed `bge-m3`).

## 2. Lọc nhãn khi truy vấn

- `ChunkIndex.search(..., tags=..., tag_mode="any"|"all")` lọc tập ứng viên **trước** khi xếp hạng
  Dense và BM25 để nhãn ít chunk (như `che_tai_xu_phat`) không bị rớt khỏi top-k toàn cục.
- Không truyền `tags` → giữ nguyên 100% đường chạy và điểm baseline.
- `DEFAULT_TAXONOMY` trong `search/tagger.py` giữ sẵn tên tiếng Việt 14 nhãn để API/Web UI hiển thị
  ngay cả khi `tagger-api` đang tắt.

## 3. Lệnh & API

```powershell
$env:RAGCORE_TAGGER_URL = "http://127.0.0.1:8002"
uv run rag-core --retag                                         # backfill toàn bộ DB (~30–40s CPU)
uv run rag-core --retag --only-untagged                         # chỉ chunk chưa có nhãn
uv run rag-core --search "mức phạt tiền" --tags che_tai_xu_phat # lọc OR; thêm --tag-mode all cho AND
```

- `GET /v1/tags`: trả 14 nhãn kèm số chunk thực tế trong `Corpus` và cờ `tagger_enabled`.
- `POST /v1/tags/retag?only_untagged=false`: kích hoạt backfill + reload `Corpus` (trả `503` nếu
  chưa đặt `RAGCORE_TAGGER_URL`).
- `POST /v1/search` & `POST /v1/chat`: nhận thêm `tags: list[str]` và `tag_mode: "any" | "all"`.
- Docker Compose: bật kèm profile `--profile tagger` (xem [docker.md](docker.md)).

## 4. Kiểm chứng

`uv run pytest src/rag-core/tests/test_tagger.py -q` (MockTransport, không cần `tagger-api`).
