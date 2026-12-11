# store.py — schema SQLite

## 1. Vai trò

Lưu kết quả ingest để không phải parse PDF lại mỗi lần. Ba bảng: tài liệu, chunk, vector. Không ORM,
không thư viện ngoài — chỉ `sqlite3` + `numpy`.

## 2. DDL (nằm ở `schema.py`, `SCHEMA_VERSION = 2`)

```sql
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA user_version = 1;

CREATE TABLE documents (
  id               TEXT PRIMARY KEY,      -- uuid4
  sha256           TEXT NOT NULL UNIQUE,  -- dedupe file trùng
  filename         TEXT NOT NULL,
  title            TEXT NOT NULL,
  page_count       INTEGER NOT NULL,
  char_count       INTEGER NOT NULL,
  chunk_count      INTEGER NOT NULL,
  pipeline_version TEXT NOT NULL,         -- "core-v1"
  embedding_model  TEXT NOT NULL,
  embedding_dim    INTEGER NOT NULL,
  status           TEXT NOT NULL DEFAULT 'ready',
  error            TEXT,
  metadata_json    TEXT NOT NULL DEFAULT '{}',
  created_at       TEXT NOT NULL,         -- ISO8601 UTC
  updated_at       TEXT NOT NULL
);

CREATE TABLE chunks (
  id           TEXT PRIMARY KEY,
  document_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ordinal      INTEGER NOT NULL,
  text         TEXT NOT NULL,
  section_path TEXT NOT NULL,
  page_from    INTEGER NOT NULL,
  page_to      INTEGER NOT NULL,
  char_count   INTEGER NOT NULL,
  UNIQUE (document_id, ordinal)
);

CREATE TABLE chunk_vectors (
  chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  model    TEXT NOT NULL,
  dim      INTEGER NOT NULL,
  vector   BLOB NOT NULL                  -- float32 little-endian, đã L2-normalize
);

CREATE INDEX idx_chunks_document ON chunks(document_id);
```

## 3. Quyết định và lý do

| Quyết định                            | Lý do                                                                         |
| ------------------------------------- | ----------------------------------------------------------------------------- |
| `id` uuid4 + `sha256` UNIQUE          | API dùng id ổn định; sha chặn ingest trùng file                               |
| `chunk_vectors` tách bảng, có `model` | duyệt chunk không kéo theo blob 4KB; đổi model thêm dòng thay vì đổi schema   |
| vector lưu BLOB float32               | 1024 chiều = 4KB/chunk; nạp bằng `np.frombuffer`, không cần ANN store         |
| `pipeline_version`                    | đổi chunker/markdown thì chunk cũ không còn đúng ranh giới → buộc re-ingest   |
| `embedding_model` + `embedding_dim`   | vector khác model không được trộn                                             |
| `status`/`error`                      | ingest lỗi vẫn truy vết được, không mất dấu                                   |
| `metadata_json`                       | chỗ cho `doc_number`, ngày ban hành, nguồn… mà không phải migrate sớm         |
| `ON DELETE CASCADE`                   | xoá tài liệu là sạch chunk + vector, không mồ côi                             |
| `PRAGMA user_version`                 | migrate bằng danh sách `(version, sql)` trong code, không cần Alembic         |
| Không có bảng FTS/BM25                | BM25 dựng lại trong RAM khi load; 98 chunk tốn ~1ms, lưu tf/idf là tối ưu sớm |

## 2.1 Migration v2

```sql
ALTER TABLE documents ADD COLUMN kind TEXT NOT NULL DEFAULT 'pdf_text';
ALTER TABLE documents ADD COLUMN ocr_engine TEXT;
ALTER TABLE documents ADD COLUMN scan_pages INTEGER NOT NULL DEFAULT 0;
ALTER TABLE chunks ADD COLUMN verified INTEGER NOT NULL DEFAULT 1;
ALTER TABLE chunks ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0;
CREATE TABLE pages (document_id, page_no, source, chars, confidence, PRIMARY KEY(document_id, page_no));
```

- `kind`: `pdf_text` | `pdf_scan` | `mixed` | `docx` | `xlsx`; `scan_pages` = số trang OCR.
- `verified` của chunk = min(confidence các trang mà chunk phủ) ≥ `RAGCORE_OCR_MIN_CONFIDENCE`
  (trang text layer coi là 1.0). Doc cũ sau migrate mặc định `pdf_text`, `verified=1`.

## 4. Quy tắc ingest

1. Tính `sha256` của file; trùng → **trả id cũ**, không ghi gì (idempotent).
2. `force=True` → xoá bản cũ **và** ghi bản mới trong cùng một transaction; lỗi giữa chừng không làm
   mất tài liệu cũ.
3. Ghi trong **một transaction**: `documents` → `chunks` → `chunk_vectors`; lỗi giữa chừng thì không
   để lại tài liệu rác.
4. Kiểm tra trước khi ghi: số chunk = số vector, vector là ma trận 2 chiều.
5. `Store` chỉ quản DB; xoá file PDF đã lưu là việc của `Service.delete()` (API).

## 5. Ghi dữ liệu qua CLI

```powershell
uv run rag-core --ingest                     # nạp toàn bộ data/raw/pdf
uv run rag-core --ingest <file.pdf> --force  # nạp lại, thay bản cũ
```

Kết quả in: file nào nạp/bỏ qua/lỗi, số tài liệu, số chunk, kích thước DB.

## 6. Nạp corpus

`load_corpus()` trả `(list[Chunk], np.ndarray float32)`, sắp theo
`(created_at, document_id, ordinal)` để thứ tự ổn định giữa các lần chạy. Mỗi `Chunk` được điền
`document` (tiêu đề) và `document_id` (uuid) từ DB. Corpus trộn nhiều số chiều → raise lỗi rõ ràng
thay vì crash mơ hồ ở `np.stack`.

## 7. Kiểm tra tương thích

`check_compat(embedding_model)` trả danh sách tài liệu có `embedding_model` hoặc `pipeline_version`
khác hiện tại — tức là phải re-ingest trước khi search.

## 8. Chưa có (để bước sau)

- `doc_versions`: lịch sử nội dung của cùng một văn bản khi bản mới thay bản cũ.
- Bảng `collections`/`users`: multi-tenant, phân quyền.
- FTS5/ANN: chỉ cần khi corpus lớn hơn vài chục nghìn chunk.
- `ingest_jobs`: ingest nền cho API (v1 chạy đồng bộ).

## 9. Số liệu thực đo

Ingest 7 PDF thật vào `data/rag-core/rag.db`:

| Chỉ số                        | Giá trị                               |
| ----------------------------- | ------------------------------------- |
| Tài liệu / chunk              | 7 / 98                                |
| Kích thước DB                 | 1.07 MB                               |
| `load_corpus()`               | 98 chunk, vector `(98, 1024) float32` |
| `check_compat("BAAI/bge-m3")` | `[]` (không lệch)                     |
| Test                          | 10 test riêng cho store, tổng 51 test |

## 10. Kiểm chứng

```powershell
uv run pytest src/rag-core/tests/test_store.py -q
```
