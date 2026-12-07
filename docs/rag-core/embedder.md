# embedder.py — vector hoá văn bản

## 1. Model

| Mục               | Giá trị                                              |
| ----------------- | ---------------------------------------------------- |
| Model mặc định    | `BAAI/bge-m3` (sentence-transformers)                |
| Số chiều          | 1024                                                 |
| Kích thước tải về | ~2.3GB (lần chạy đầu, cần mạng)                      |
| Device            | `cpu` mặc định, đổi bằng `RAGCORE_EMBED_DEVICE=cuda` |
| Batch             | 16                                                   |

## 2. Hợp đồng dữ liệu

```python
from app.embedder import get_embedder

embedder = get_embedder()            # singleton, chỉ nạp model 1 lần
vectors = embedder.embed(texts)      # ndarray float32, shape (n, 1024)
```

- Vector đã **chuẩn hoá L2** (`normalize_embeddings=True`) nên cosine similarity chính là dot
  product — bước search sau này chỉ cần một phép nhân ma trận.
- `float32` để tiết kiệm RAM (1024 chiều × 4 byte ≈ 4KB/chunk); `float64` không cải thiện chất
  lượng.
- `embed([])` trả `(0, 1024)` thay vì lỗi, để pipeline xử lý tài liệu rỗng an toàn.
- `dimension` có fallback vì sentence-transformers 6.x đổi tên method (`get_embedding_dimension`
  thay cho `get_sentence_embedding_dimension`).

## 3. Nên embed text nào

Dùng `chunker.build_embed_text(chunk, title)`, **không** embed `chunk.text` trực tiếp:

```text
<title> | <section_path>
<chunk text>
```

Thêm tiêu đề + vị trí giúp chunk ngắn như "Điều 25. Trách nhiệm thi hành" vẫn tìm được theo tên văn
bản, gần như miễn phí về chi phí. Khi trả kết quả cho người dùng thì vẫn dùng `chunk.text` gốc để
trích dẫn sạch.

## 4. Bẫy

- **Đổi model = đổi số chiều** → phải re-embed toàn bộ dữ liệu và index lại. Không trộn vector của 2
  model trong cùng một DB.
- **Lần đầu chạy** tải ~2.3GB; đặt `HF_HOME` nếu muốn cache ở ổ khác.
- **OOM RAM**: tăng batch 32 chỉ khi còn dư RAM; CPU 16 vẫn ổn với tài liệu cá nhân.
- Model chạy CPU: 98 chunk mất vài giây đến vài chục giây tuỳ máy, nên ingest nên chạy nền khi làm
  API (bước sau).

## 5. Kiểm chứng

```bash
# embed thật toàn bộ 7 PDF
..\..\.venv\Scripts\python.exe -m scripts.run_core --embed --show 0

# test nhanh bằng model nhỏ đã cache (không tải bge-m3)
$env:RAGCORE_EMBED_MODEL="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```
