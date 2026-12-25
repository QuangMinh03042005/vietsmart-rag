# api/ — HTTP API

## 1. Chạy

```powershell
uv run rag-core-api                      # 127.0.0.1:8001; Swagger /docs, OpenAPI /openapi.json
uvicorn rag_core.api.main:app --port 8001  # tương đương
```

Cần Ollama cho `/v1/chat`; endpoint khác không cần LLM.

## 2. Kiến trúc runtime

```text
lifespan: mở SQLite → Service dựng Corpus (chunks, vectors, index) một lần
request : service.snapshot() → Corpus bất biến, khớp cả 3 thành phần
ingest  : ghi SQLite → reload Corpus mới → swap dưới lock
delete  : xoá DB (cascade) + file đã lưu → reload
health  : "degraded" + stale_documents nếu vector cũ khác model hiện tại
```

Mỗi thread có connection SQLite riêng (`check_same_thread=False`, WAL, busy_timeout 5s).

## 3. Endpoint

- `GET /` (Web UI tĩnh tại `/` + `/static/*`), `GET /health` (public: trạng thái + số tài
  liệu/chunk), `GET /v1/stats` (store + model + `corpus_loaded`).
- `POST /v1/documents` (multipart: `file`, `title?`, `background?`); `GET /v1/jobs/{job_id}` (trạng
  thái job nền).
- `GET /v1/documents` (`limit/offset`), `GET /v1/documents/{id}`, `GET /v1/documents/{id}/chunks`
  (`total` = tổng chunk), `DELETE /v1/documents/{id}` (cascade + file, 204).
- `POST /v1/search` (`{query, top_k, tags, tag_mode, document_ids}` → hits + điểm từng nhánh),
  `POST /v1/chat` (`{question, top_k, stream, tags, tag_mode, document_ids, history}` → answer +
  citations + `rewritten_question`), `GET /v1/tags` & `POST /v1/tags/retag`
  ([tagger.md](tagger.md)).

## 4. Hợp đồng request/response

```powershell
Invoke-RestMethod http://127.0.0.1:8001/v1/documents -Method Post -Form @{ file = Get-Item "a.pdf" }
```

- Upload: `201` nạp mới; `200` + `deduped: true` nếu sha256 đã có (trả chính tài liệu đó — **xoá là
  xoá bản gốc**); `background=true` hoặc `RAGCORE_BACKGROUND_INGEST=true` → `202` + `job.id`, poll
  `GET /v1/jobs/{id}` tới `done` (kèm `document_id`) hoặc `failed` (`error`). PDF scan **phải** dùng
  nền (OCR ~2 phút/trang). Parse lỗi `422` → xoá file vừa ghi.
- Tài liệu có `kind` (`pdf_text|pdf_scan|mixed|docx|xlsx|pptx|html|md|csv|txt|eml`), `scan_pages`,
  `ocr_engine`; chunk/hit/citation có `verified`, `confidence` (chunk phủ trang scan confidence thấp
  → `verified=false`).
- Search trả `hits[]`: `rank`, `score_fused`, `score_dense`, `score_bm25`, `score_rerank` (null nếu
  tắt reranker), `weak_match`, `document`, `document_id`, `section_path`, `page_from`, `page_to`,
  `snippet`.
- Chat trả `answer, citations[], refused, reason`; `refused=true` → `citations` rỗng, `reason` là
  `no_hits|weak_match|llm_empty|no_citation|bad_citation|llm_error`. Stream SSE:
  `data: {"type":"citations"}` → `{"type":"delta","text":...}` → (nếu lỗi:
  `{"type":"error","message":...}`) → `{"type":"done",...}` → `data: [DONE]`.

## 5. Xác thực & lỗi

Đặt `RAGCORE_API_KEY` → mọi endpoint (trừ `/`, `/static/*`, `/health`, `/docs`, `/redoc`,
`/openapi.json`) cần header `X-API-Key`; không đặt → mở (local).

- 401 thiếu/sai `X-API-Key` khi đã bật; 404 tài liệu không tồn tại.
- 413 upload quá `RAGCORE_MAX_UPLOAD_MB`; 415 sai định dạng; 422 file mã hoá/không đọc được hoặc
  body sai schema; 500 lỗi store không dự kiến.

## 6. Giới hạn & kiểm chứng

- Ingest mặc định **đồng bộ** (2 trang ~5s, 27 trang ~15s); OCR 1 trang ~111s → dùng nền. Job
  registry nằm RAM: restart mất trạng thái job (tài liệu đã ghi vẫn còn).
- Không tự re-embed: đổi `RAGCORE_EMBED_MODEL` → `/health` báo `degraded` tới khi ingest lại
  (`check_compat` trong [store.md](store.md)). Một process, index trong RAM; nhiều worker nạp riêng.
- Không job queue, không resume upload dở, không multi-user/phân quyền; corpus > vài chục nghìn
  chunk sẽ cần ANN.
- Test: `uv run pytest src/rag-core/tests/test_api.py -q` (TestClient + DB tạm + embedder giả +
  monkeypatch LLM, không cần Ollama).
