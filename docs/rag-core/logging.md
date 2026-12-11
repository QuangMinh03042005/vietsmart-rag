# Logging

## 1. Cấu hình

| Biến                | Mặc định                          | Ý nghĩa                                      |
| ------------------- | --------------------------------- | -------------------------------------------- |
| `RAGCORE_LOG_LEVEL` | `INFO`                            | `debug` để xem chi tiết từng trang OCR/cache |
| `RAGCORE_LOG_JSON`  | `false`                           | `true` → mỗi dòng một JSON object            |
| `RAGCORE_LOG_FILE`  | `data/rag-core/logs/rag-core.log` | file xoay vòng 5MB × 3; đặt rỗng để tắt      |

- Log đi **stderr** (CLI vẫn dùng stdout cho báo cáo người đọc) và **file** nếu cấu hình.
- `setup_logging` idempotent: gọi nhiều lần (uvicorn reload, test) không nhân handler.
- CLI có `--log-level`; API đọc từ Settings lúc startup.

## 2. Định dạng

```text
2026-12-11 00:50:12 INFO    rag_core.service req=-        corpus docs=7 chunks=98 stale=0
2026-12-11 00:50:14 INFO    rag_core.service req=ab12cd34 search q_len=34 top_k=5 hits=5 top=0.773 weak=False 62.1ms
2026-12-11 00:50:14 INFO    rag_core.api     req=ab12cd34 http POST /v1/search 200 64.1ms
2026-12-11 00:51:20 INFO    rag_core.ingest  req=ab12cd34 ingest file=scan.pdf sha=4f2a91cc pages_text=0 pages_ocr=1 chunks=3 kind=pdf_scan 112.4s
2026-12-11 00:51:20 INFO    rag_core.ocr     req=ab12cd34 ocr page=1 dpi=200 lines=14 conf=0.991 111.2s
2026-12-11 00:53:31 INFO    rag_core.jobs    req=-        job done id=4771c6c6 doc=4d3f4059 chunks=3 131.4s
```

JSON:
`{"time":"...","level":"INFO","logger":"rag_core.service","request_id":"ab12cd34","message":"..."}`

## 3. Sự kiện được log (INFO)

| Nhóm   | Nội dung                                                                     |
| ------ | ---------------------------------------------------------------------------- |
| ingest | skip (sha, title) hoặc done (file, sha8, pages text/ocr, chunks, kind, giây) |
| OCR    | từng trang: page, dpi, lines, confidence, giây                               |
| corpus | reload: docs, chunks, stale                                                  |
| search | q_len, top_k, hits, top score, weak, ms — **không log nội dung câu hỏi**     |
| answer | refused, reason, citations, hits, giây; stream log khi từ chối/kết thúc      |
| LLM    | model, HTTP status, giây                                                     |
| job    | start / done (doc, chunks, giây) / failed (traceback)                        |
| HTTP   | method, path, status, ms; trả header `X-Request-ID`                          |
| upload | reject 413/415; done (name, sha, deduped, chunks, kind); background (job)    |

## 4. Không log

- Nội dung tài liệu, chunk, prompt gửi LLM, câu trả lời.
- Nội dung câu hỏi/tìm kiếm (chỉ `q_len`).
- API key, header `Authorization`, body upload.
- Vector/embedding.

## 5. Kiểm chứng

```powershell
uv run pytest src/rag-core/tests/test_logging.py -q
uv run rag-core --search "thời hạn bảo vệ" --log-level debug
uv run rag-core-api   # xem data/rag-core/logs/rag-core.log
```
