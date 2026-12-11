# main.py + schemas.py — HTTP API

## 1. Chạy

```powershell
uv run rag-core-api                                   # 127.0.0.1:8001
uvicorn rag_core.main:app --port 8001          # tương đương
```

Swagger ở `http://127.0.0.1:8001/docs`, OpenAPI ở `/openapi.json`. Cần Ollama cho `/v1/chat`; các
endpoint khác không cần LLM.

## 2. Kiến trúc runtime

```text
lifespan: mở SQLite -> Service dựng Corpus (chunks, vectors, index) một lần
request : mỗi endpoint lấy service.snapshot() -> Corpus bất biến, khớp cả 3 thành phần
ingest  : ghi SQLite -> reload tạo Corpus mới rồi swap một lần dưới lock
delete  : xoá DB (cascade) + xoá file PDF đã lưu -> reload
health  : trả "degraded" + stale_documents khi vector cũ khác model hiện tại
```

Mỗi thread có connection SQLite riêng (`check_same_thread=False`, WAL, busy_timeout 5s).

## 3. Endpoint

| Method | Path                        | Chức năng                                        |
| ------ | --------------------------- | ------------------------------------------------ |
| GET    | `/health`                   | trạng thái + số tài liệu/chunk (public)          |
| GET    | `/v1/stats`                 | thống kê store + model + corpus_loaded           |
| POST   | `/v1/documents`             | upload PDF (`file`, `title?`, `background?`)     |
| GET    | `/v1/jobs/{job_id}`         | trạng thái job ingest nền                        |
| GET    | `/v1/documents`             | danh sách, `limit/offset`                        |
| GET    | `/v1/documents/{id}`        | chi tiết                                         |
| GET    | `/v1/documents/{id}/chunks` | chunk của tài liệu                               |
| DELETE | `/v1/documents/{id}`        | xoá cascade, 204                                 |
| POST   | `/v1/search`                | `{query, top_k}` → hits + điểm từng nhánh        |
| POST   | `/v1/chat`                  | `{question, top_k, stream}` → answer + citations |

## 4. Ví dụ

### Upload

```powershell
$r = Invoke-RestMethod -Uri http://127.0.0.1:8001/v1/documents -Method Post `
  -Form @{ file = Get-Item "data/raw/pdf/6656-QĐ-UBND ngày 08.10.2026 (Quy chế).pdf" }
$r.document.id; $r.document.chunk_count; $r.deduped
```

- `201` nạp mới, `200` + `deduped: true` khi sha256 đã có.
- `background=true` (hoặc `RAGCORE_BACKGROUND_INGEST=true`) → trả `202` + `job.id`; poll
  `GET /v1/jobs/{id}` tới `done` (kèm `document_id`) hoặc `failed` (kèm `error`). Bắt buộc dùng chế
  độ này cho PDF scan vì OCR ~2 phút/trang.
- Upload trùng sha của tài liệu đã có sẽ trả về chính tài liệu đó; **xoá nó là xoá bản gốc**.
- Parse lỗi (`422`) thì file vừa ghi bị xoá, không để rác trong `pdfs/`.
- `DELETE` xoá cả bản ghi DB lẫn file PDF tương ứng.
- Tài liệu trả thêm `kind` (`pdf_text|pdf_scan|mixed`), `scan_pages`, `ocr_engine`;
  chunk/hit/citation có `verified` và `confidence` (chunk phủ trang scan có confidence thấp →
  `verified=false`).
- `GET .../chunks` trả `total` là tổng số chunk của tài liệu (không phải số item trang hiện tại).
- `413` file vượt `RAGCORE_MAX_UPLOAD_MB`, `415` sai định dạng (chỉ `.pdf/.docx/.xlsx`), `422` không
  đọc được nội dung.

### Search

```json
{ "query": "thời hạn bảo vệ bí mật nhà nước", "top_k": 3 }
```

Trả `query` + `hits[]`, mỗi hit có: `rank`, `score_fused`, `score_dense`, `score_bm25`,
`weak_match`, `document`, `document_id`, `section_path`, `page_from`, `page_to`, `snippet`.

### Chat

```json
{ "question": "Thời hạn bảo vệ bí mật nhà nước là bao lâu?", "top_k": 5, "stream": false }
```

Trả `answer, citations[], refused, reason`. Khi `refused=true` thì `citations` rỗng và `reason` là
`no_hits | weak_match | llm_empty | no_citation | bad_citation | llm_error`.

### Chat streaming

```text
data: {"type": "citations", "citations": [...]}
data: {"type": "delta", "text": "Thời hạn bảo vệ"}
data: {"type": "done", "refused": false, "reason": null}
data: [DONE]
```

## 5. Xác thực

Đặt `RAGCORE_API_KEY` → mọi endpoint (trừ `/health`, `/docs`, `/redoc`, `/openapi.json`) yêu cầu
header `X-API-Key`. Không đặt → mở, phù hợp chạy local.

## 6. Lỗi

| Mã  | Khi nào                                         |
| --- | ----------------------------------------------- |
| 401 | thiếu/sai `X-API-Key` khi đã bật                |
| 404 | tài liệu không tồn tại                          |
| 413 | upload quá `RAGCORE_MAX_UPLOAD_MB`              |
| 415 | không phải PDF (magic `%PDF`)                   |
| 422 | PDF mã hoá/không có text layer; body sai schema |
| 500 | lỗi store không dự kiến                         |

## 7. Giới hạn (chấp nhận ở v1)

- Mặc định ingest **đồng bộ** (2 trang ~5s, 27 trang ~15s); OCR 1 trang ~111s → dùng
  `background=true`.
- Job registry nằm trong RAM: restart server sẽ mất trạng thái job (tài liệu đã ghi vẫn còn).
- Không tự re-embed: đổi `RAGCORE_EMBED_MODEL` sẽ khiến `/health` báo `degraded` cho tới khi ingest
  lại (xem `check_compat` trong `store.md`).
- Một process, index trong RAM; chạy nhiều worker sẽ mỗi worker nạp riêng (chưa hỗ trợ).
- Không có job queue, không resume upload dở, không multi-user/phân quyền.
- Chat không có lịch sử hội thoại; mỗi câu độc lập.
- Corpus > vài chục nghìn chunk sẽ cần ANN (v2).

## 8. Kết quả smoke (server thật, DB 98 chunk, Ollama qwen3:4b)

| Bước                         | Kết quả                                                               |
| ---------------------------- | --------------------------------------------------------------------- |
| `GET /health`                | `{"status":"ok","documents":7,"chunks":98,"stale_documents":0}`       |
| Background upload            | `202` + job `processing` → `done` + `document_id`; `kind=pdf_text`    |
| Background upload scan (OCR) | `kind=pdf_scan`, `scan_pages=1`, 3 chunk, `verified=true`, conf 0.991 |
| `GET /v1/stats`              | 7 tài liệu, 98 chunk, bge-m3 1024d, DB 708 KB, `corpus_loaded: true`  |
| `POST /v1/search`            | top-1 Điều 16 (dense 0.7729)                                          |
| `POST /v1/chat`              | `refused=false`, 3 citation, trả lời đúng 30/20/10 năm                |

## 9. Kiểm chứng

```powershell
uv run pytest src/rag-core/tests/test_api.py -q
uv run rag-core-api
# terminal khác:
Invoke-RestMethod http://127.0.0.1:8001/health
```

Test API dùng `TestClient` + DB tạm + embedder giả + monkeypatch LLM, không cần Ollama, không tải
model.
