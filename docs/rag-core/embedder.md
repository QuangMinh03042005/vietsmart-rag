# embedder.py — vector hoá văn bản

## 1. Model & hợp đồng dữ liệu

`BAAI/bge-m3` (sentence-transformers), **1024 chiều**, ~2.3GB tải lần đầu, device `cpu`
(`RAGCORE_EMBED_DEVICE=cuda`), batch 16.

```python
from rag_core.search.embedder import get_embedder

embedder = get_embedder()          # singleton, nạp model 1 lần
vectors = embedder.embed(texts)    # ndarray float32, shape (n, 1024), đã chuẩn hoá L2
```

- Vector đã **chuẩn hoá L2** (`normalize_embeddings=True`) → cosine = dot product; `float32`
  (4KB/chunk). `embed([])` trả `(0, 1024)`; `dimension` có fallback vì sentence-transformers 6.x đổi
  tên method.

## 2. Nên embed text nào

Dùng `chunker.build_embed_text(chunk, title)`, **không** embed `chunk.text` trực tiếp:
`<title> | <section_path>\n<chunk text>`. Thêm tiêu đề + vị trí giúp chunk ngắn vẫn tìm được theo
tên văn bản; khi trả kết quả vẫn dùng `chunk.text` gốc để trích dẫn sạch.

## 3. Bẫy & kiểm chứng

- **Đổi model = đổi số chiều** → phải re-embed toàn bộ + index lại; không trộn vector 2 model. Lần
  đầu tải ~2.3GB (đặt `HF_HOME` nếu muốn cache ổ khác). **OOM RAM**: chỉ tăng batch 32 khi dư RAM.
  CPU: ~2,1 giây/chunk (5.847 chunk mất ~3 giờ) → ingest dài nên chạy nền. Đổi tiêu đề tài liệu
  (`build_embed_text` có title) → chunk đó cần embed lại.
- `uv run rag-core --embed --show 0` (embed thật toàn bộ tài liệu trong `data/raw/pdf`);
  `uv run pytest src/rag-core/tests/test_embedcache.py -q`.
