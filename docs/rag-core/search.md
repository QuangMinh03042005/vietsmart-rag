# index.py + embedcache.py — tìm kiếm hybrid

File docs đặt tên `search.md` để không trùng với `index.md` (trang chủ docs).

## 1. Vai trò

- `index.py`: `ChunkIndex` dựng chỉ mục **trong RAM** từ `list[Chunk]` + ma trận vector; `search()`
  trả `SearchHit` đã xếp hạng kèm điểm từng nhánh.
- `embedcache.py`: giữ vector trên đĩa để đổi câu truy vấn không phải embed lại 98 chunk.

## 2. BM25 (tự viết)

```text
idf(t)  = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score   = Σ idf(t) · tf·(k1+1) / (tf + k1·(1 - b + b·L/avgL))
k1 = 1.5, b = 0.75
```

- Token qua `rag_core.text.tokenize`: chữ thường, **bỏ dấu**, bỏ dấu câu → "bí mật" và "bi mat" cho
  cùng kết quả.
- Query nhiều token: cộng dồn điểm; token không có trong corpus bị bỏ qua.
- `k1=1.5`, `b=0.75` là mặc định phổ biến; chunk ~900 ký tự nên chưa cần chỉnh. Chỉ chỉnh khi có
  eval chứng minh cần.

## 3. Dense (cosine)

Vector đã chuẩn hoá L2 ở `embedder.embed()` nên cosine = dot product:
`scores = vectors @ query_vector`. Brute force với 98 chunk < 1ms; tới ~50k chunk vẫn dưới 100ms nên
chưa cần ANN.

## 4. RRF (Reciprocal Rank Fusion)

```text
score(d) = Σ w_i / (k + rank_i(d)),  k = 60, w_dense = 1.0, w_bm25 = 0.5
```

- Lấy `top_k × 4` ứng viên mỗi nhánh rồi hợp nhất.
- Bỏ ứng viên BM25 có điểm 0: chunk không khớp từ khoá nào thì không được cộng điểm chỉ vì "có mặt
  trong danh sách".
- Vì sao RRF: điểm BM25 (hàng chục) và cosine (0..1) khác thang đo; trộn theo **hạng** ổn định,
  không phải chuẩn hoá điểm bằng tay.
- Trọng số dense cao hơn vì đã kiểm chứng: cùng hạng thì dense thắng, nhưng chunk khớp cả hai tín
  hiệu vẫn lên đầu.

## 5. Cache vector (embedcache.py)

- Key = `sha256(text)[:16]` trên đúng chuỗi đem đi embed (`build_embed_text`).
- File `data/rag-core/embeddings.npz` gồm `keys` + `vectors`; lần chạy sau chỉ embed phần thiếu
  (thường là 1 vector của query).
- **Đổi model = đổi số chiều** → cache bị bỏ và embed lại toàn bộ (có cảnh báo trong log).
- Sửa chunker → nội dung đổi → key đổi → chunk đó tự embed lại; entry cũ nằm lại trong file (rác
  nhỏ), xoá tay `embeddings.npz` khi muốn dọn.

## 6. weak_match

`dense < 0.5` → `weak_match=True`. Chưa chặn gì ở tầng search; bước answer dùng cờ này để trả lời
"không tìm thấy thông tin trong tài liệu" thay vì bịa.

Ngưỡng 0.5 trùng mặc định `answer_min_dense` và được chọn từ gold 116 câu (xem
`docs/rag-core/eval.md` mục 5.4): chặn ~30% câu ngoài phạm vi, không chặn nhầm câu trả lời được.
Ngưỡng 0.55 chặn 61% nhưng làm 7% câu dương bị chặn nhầm, nên không dùng.

## 7. Cách chạy

```powershell
uv run rag-core --search "thời hạn bảo vệ bí mật nhà nước" --top-k 5 --show 0
```

Search đọc chunk + vector từ `data/rag-core/rag.db` (phải chạy `rag-core --ingest` trước), không
parse PDF lại. Đo thực tế: lệnh mất **6.1s**, phần lớn là nạp bge-m3; khi model đã nạp (eval 21 câu)
mỗi truy vấn khoảng **0.03–0.05s**.

### 7.1 Kết quả chạy thử (7 PDF, 98 chunk, bge-m3 CPU)

| Truy vấn                                       | Top-1                                      | Ghi chú                            |
| ---------------------------------------------- | ------------------------------------------ | ---------------------------------- |
| thời hạn bảo vệ bí mật nhà nước là bao lâu     | Điều 16. Thời hạn bảo vệ                   | dense 0.775, bm25 13.7             |
| mang tài liệu bí mật ra khỏi nơi lưu giữ       | Điều 11. Mang tài liệu ra khỏi nơi lưu giữ | top-3 đều thuộc Điều 11            |
| trách nhiệm của người đứng đầu cơ quan, đơn vị | Điều 25. Trách nhiệm thi hành              | Điều 23 (đúng chủ đề hơn) ở hạng 2 |

- Lần chạy đầu: **91.5s** (tải model + embed 98 chunk), các lần sau **0.4–0.5s** vì chỉ embed câu
  truy vấn.
- Đây là 3 truy vấn thủ công, **không phải eval**; chưa đủ để kết luận chất lượng.

## 8. Hạn chế (chấp nhận ở v1)

- Chưa có reranker; RRF chỉ trộn 2 tín hiệu.
- Chưa lọc theo tài liệu / khoảng trang.
- BM25 token đơn, không stemming tiếng Việt.
- Chưa đo chất lượng bằng bộ câu hỏi chuẩn (sẽ làm ở bước eval).

## 9. Kiểm chứng

```powershell
uv run pytest src/rag-core/tests/test_index.py src/rag-core/tests/test_embedcache.py -q
```
