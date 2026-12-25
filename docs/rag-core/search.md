# index.py + embedcache.py + reranker.py — tìm kiếm hybrid

File đặt tên `search.md` để không trùng `index.md`.

## 1. Vai trò

`index.py`: `ChunkIndex` dựng chỉ mục **trong RAM** từ `list[Chunk]` + ma trận vector; `search()`
trả `SearchHit` đã xếp hạng kèm điểm từng nhánh. `embedcache.py`: cache vector trên đĩa.
`reranker.py`: CrossEncoder tuỳ chọn, chấm lại `top_n` ứng viên RRF và trả `score_rerank`.

## 2. BM25 (tự viết)

```text
idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score  = Σ idf(t) · tf·(k1+1) / (tf + k1·(1 - b + b·L/avgL))   k1=1.5, b=0.75
```

Token qua `rag_core.text.tokenize` (chữ thường, bỏ dấu, bỏ dấu câu → "bí mật" = "bi mat"); nhiều
token cộng dồn, token không có trong corpus bị bỏ qua. `k1=1.5`, `b=0.75` là mặc định phổ biến,
chunk ~900 ký tự nên chưa cần chỉnh.

## 3. Dense & RRF

- Vector L2-normalize ở `embedder.embed()` → cosine = dot product `vectors @ query_vector`; brute
  force đủ nhanh tới ~50k chunk, chưa cần ANN.
- RRF: `score(d) = Σ w_i / (k + rank_i(d))`, `k=60`, `w_dense=1.0`, `w_bm25=0.5`; lấy `top_k × 4`
  ứng viên mỗi nhánh rồi hợp nhất, bỏ ứng viên BM25 điểm 0. Trộn theo hạng vì BM25 và cosine khác
  thang đo; dense nặng hơn (đã kiểm chứng: cùng hạng dense thắng).

## 4. Cache & weak_match

- Cache: key `sha256(text)[:16]` trên đúng chuỗi embed (`build_embed_text`); file
  `data/rag-core/embeddings.npz` (`keys` + `vectors`), lần sau chỉ embed phần thiếu. Đổi model/độ
  chiều → bỏ cache, embed lại; sửa chunker → key đổi, chunk đó tự embed lại (entry cũ nằm lại tới
  khi xoá tay).
- `dense < 0.5` → `weak_match=True` (trùng `answer_min_dense`); khi reranker bật, cờ này xét dense
  lớn nhất trong tập ứng viên trước rerank. Search không chặn, bước answer dùng cờ này để từ chối
  thay vì gọi LLM. Ngưỡng chọn từ gold ([eval.md](eval.md) mục 4.1): 0.5 chặn ~9% câu âm, 0.8% câu
  dương; 0.55 chặn 33% nhưng 7,4% câu dương bị chặn nhầm; margin top1−top2 không tách tốt hơn.

## 5. Reranker tuỳ chọn

- `RAGCORE_RERANK_MODEL` rỗng = tắt (mặc định); đặt tên model CrossEncoder để bật; lấy
  `max(top_k, RAGCORE_RERANK_TOP_N)` ứng viên RRF rồi rerank theo `build_embed_text`. `SearchHit`
  thêm `score_rerank` (None khi tắt); API/CLI vẫn tương thích. `RAGCORE_ANSWER_MIN_RERANK` (rỗng =
  tắt) thêm ngưỡng từ chối theo `score_rerank` trong `rag.answer`.
- Spike trên dev (gold_v2 99 câu, baseline R@1 0.850 / R@5 0.950 / MRR 0.893):
  `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` cho R@1 0.860 / R@5 0.950 / MRR 0.893, ~2,8s/20 cặp
  CPU; `BAAI/bge-reranker-v2-m3` ~31s/20 cặp CPU nên không khả thi, chưa eval đầy đủ.
- Gate bật mặc định (cần +≥0.02 R@1 hoặc MRR và p50 retrieval ≤2s) **không đạt** → reranker giữ
  opt-in; tune ngưỡng bằng `scripts/tune_abstain.py --split dev`.

## 6. Hạn chế & kiểm chứng

Chưa có reranker mặc định/ANN; index nằm RAM, dựng lại mỗi lần reload. `ChunkIndex.search()` hỗ trợ
lọc trước theo `document_ids` và `tags`/`tag_mode` ([tagger.md](tagger.md)).
`uv run rag-core --search "..." --top-k 5` (cần `--ingest`; lệnh khác [index.md](index.md) mục 4);
`uv run pytest src/rag-core/tests -q -k "index or embedcache or reranker"`.
