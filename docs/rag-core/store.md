# store.py — schema SQLite

## 1. Vai trò

Lưu kết quả ingest để không parse lại mỗi lần. Chỉ `sqlite3` + `numpy`, không ORM. DDL gốc:
`rag_core/storage/schema.py` (`SCHEMA_VERSION = 3`); WAL, `foreign_keys=ON`, `user_version` để
migrate. Cột `chunks.tags_json` (v3) lưu nhãn đa nhãn từ `vietsmart-chunk-tagger`
([tagger.md](tagger.md)).

## 2. Bảng (schema v2)

- `documents`: `id` (uuid4), `sha256` UNIQUE, `filename`, `title`, `page_count`, `char_count`,
  `chunk_count`, `pipeline_version`, `embedding_model`, `embedding_dim`, `status`, `error`,
  `metadata_json`, `created_at`/`updated_at` (ISO UTC), `kind`
  (`pdf_text|pdf_scan|mixed|docx|xlsx|pptx|html|md|csv|txt|eml`), `ocr_engine`, `scan_pages`.
- `chunks`: `id`, `document_id` → `documents` ON DELETE CASCADE, `ordinal`, `text`, `section_path`,
  `page_from`, `page_to`, `char_count`, `verified`, `confidence`; UNIQUE(`document_id`, `ordinal`);
  index `idx_chunks_document`.
- `chunk_vectors`: `chunk_id` → `chunks` CASCADE, `model`, `dim`, `vector` BLOB (float32
  little-endian, đã L2-normalize; 1024d = 4 KB).
- `pages` (v2): `document_id`, `page_no`, `source` (`text`/`ocr`), `chars`, `confidence`;
  PK(`document_id`, `page_no`).

`verified` của chunk = min(confidence các trang chunk phủ) ≥ `RAGCORE_OCR_MIN_CONFIDENCE` (trang
text layer tính 1.0). Doc cũ sau migrate mặc định `pdf_text`, `verified=1`; migration v2 chỉ
`ALTER TABLE ADD COLUMN` + tạo bảng `pages`.

## 3. Quyết định & quy tắc ingest

- `id` uuid4 + `sha256` UNIQUE: API dùng id ổn định; sha chặn ingest trùng file.
- `chunk_vectors` tách bảng, có `model`: duyệt chunk không kéo blob 4 KB; đổi model thêm dòng.
  Vector BLOB float32 nạp bằng `np.frombuffer`, không cần ANN store.
- `pipeline_version`, `embedding_model`/`dim`: không trộn chunk cũ sai ranh giới/khác model.
  `status`/`error`, `metadata_json`: truy vết lỗi, chỗ cho `doc_number`/ngày ban hành.
- `ON DELETE CASCADE`: xoá tài liệu sạch chunk + vector. Không FTS/BM25 table: BM25 dựng lại trong
  RAM khi load.
- Ingest: tính `sha256`; trùng → **trả id cũ**, không ghi gì (idempotent). `force=True` → xoá bản cũ
  **và** ghi bản mới trong cùng transaction; ghi một transaction `documents` → `chunks` →
  `chunk_vectors` → `pages`, lỗi giữa chừng không để tài liệu rác. Kiểm tra trước khi ghi: số chunk
  = số vector, vector là ma trận 2 chiều. `Store` chỉ quản DB; xoá file đã lưu là việc của
  `Service.delete()` (API). CLI: `uv run rag-core --ingest` (mặc định `data/raw/pdf`); `--force` nạp
  lại.

## 4. Nạp corpus & tương thích

- `load_corpus()` → `(list[Chunk], np.ndarray float32)`, sắp theo
  `(created_at, document_id, ordinal)` để thứ tự ổn định; điền `document` (tiêu đề) và `document_id`
  từ DB. Trộn nhiều số chiều → raise.
- `check_compat(embedding_model)` trả tài liệu có `embedding_model` hoặc `pipeline_version` khác
  hiện tại — phải re-ingest trước khi search.

## 5. Chưa có & kiểm chứng

`doc_versions` (lịch sử nội dung văn bản), `collections`/`users` (multi-tenant), FTS5/ANN (khi
corpus vài chục nghìn chunk), `ingest_jobs` lưu bền (API giữ job trong RAM). Test:
`uv run pytest src/rag-core/tests/test_store.py -q`.
