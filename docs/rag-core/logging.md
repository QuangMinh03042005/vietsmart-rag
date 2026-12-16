# Logging

## 1. Cấu hình & định dạng

- `RAGCORE_LOG_LEVEL=INFO` (`debug` xem chi tiết từng trang OCR/cache); `RAGCORE_LOG_JSON=false`
  (`true` → mỗi dòng một JSON object); `RAGCORE_LOG_FILE` mặc định
  `data/rag-core/logs/rag-core.log`, xoay vòng 5MB × 3, đặt rỗng để tắt.
- Log đi **stderr** (CLI vẫn dùng stdout cho báo cáo) và **file** nếu cấu hình. `setup_logging`
  idempotent (uvicorn reload, test không nhân handler). CLI có `--log-level`; API đọc Settings lúc
  startup. Định dạng: `<time> <LEVEL> <logger> req=<X-Request-ID|-> <message>`; JSON có thêm
  `request_id`; API trả header `X-Request-ID`.

## 2. Sự kiện (INFO) & không log

- Ingest / upload: skip (sha, title) hoặc done (file, sha8, pages text/ocr, chunks, kind, giây);
  reject 413/415; deduped. OCR: từng trang (page, dpi, lines, confidence, giây). Corpus reload:
  docs, chunks, stale. Job: start / done (doc, chunks, giây) / failed (traceback). HTTP: method,
  path, status, ms.
- Search: q_len, top_k, hits, top score, weak, ms — **không log nội dung câu hỏi**. Answer: refused,
  reason, citations, hits, giây. LLM: model, HTTP status, giây.
- **Không log**: nội dung tài liệu, chunk, prompt, câu trả lời; câu hỏi/tìm kiếm; API key, header
  `Authorization`, body upload; vector/embedding.

## 3. Kiểm chứng

`uv run pytest src/rag-core/tests/test_logging.py -q`;
`uv run rag-core --search "thời hạn bảo vệ" --log-level debug`.
