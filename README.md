# vietsmart-rag

Tra cứu tài liệu tiếng Việt: **hybrid search** (BM25 + dense + RRF) và **trả lời có trích dẫn** bằng
LLM local. Core là `src/rag-core`; thuật toán cốt lõi tự viết, không framework RAG.

## Trạng thái (v0.3.0)

- **Định dạng**: PDF text + OCR Surya (tuỳ chọn, extra `ocr`), DOCX, XLSX, PPTX, HTML, MD, CSV, TXT,
  EML.
- **Tìm kiếm**: bge-m3 + BM25 tự viết + RRF, lưu SQLite; citation kèm trang/Điều.
- **Trả lời**: LLM OpenAI-compatible (Ollama); 2 lớp từ chối (dense < 0.5 + LLM `KHÔNG_TÌM_THẤY`).
- **API/CLI**: FastAPI `rag-core-api` (upload nền, job, SSE); CLI `rag-core`; gold 155 câu (122
  dương
  - 33 âm) trên 99 tài liệu / 5.847 chunk, biểu đồ trong docs.

## Cài đặt

Python 3.12, uv ≥ 0.13, Ollama + `qwen3:4b-instruct-2507-q4_K_M`. Lần đầu tải bge-m3 (~2.3GB).

```powershell
uv sync
ollama pull qwen3:4b-instruct-2507-q4_K_M
Copy-Item .env.example .env    # tuỳ chọn; cấu hình: docs/rag-core/index.md mục 3
```

## Quickstart

```powershell
uv run rag-core --ingest data/raw/pdf   # trùng sha thì bỏ qua; --force nạp lại
uv run rag-core --search "thời hạn bảo vệ bí mật nhà nước" --top-k 5
uv run rag-core --ask "Thời hạn bảo vệ bí mật nhà nước là bao lâu?" --stream
uv run rag-core-api                     # 127.0.0.1:8001, Swagger /docs
```

- Dữ liệu ở `data/rag-core/rag.db` (gitignore).
- **API** ([api.md](docs/rag-core/api.md)): CRUD tài liệu + upload (multipart, `?background=true`),
  job, `/v1/search`, `/v1/chat` (SSE), `/health`, `/v1/stats`.
- **OCR** ([ocr.md](docs/rag-core/ocr.md)): `uv sync --extra ocr`; tải `llama-server` bằng
  `scripts/setup_llama_cpp.py`; đặt `RAGCORE_LLAMA_SERVER` + `RAGCORE_OCR_ENGINE=surya`; chạy
  `rag-core --ocr file.pdf`.

## Số liệu thực đo (CPU)

- Corpus: 99 tài liệu (42 Wikipedia + 57 PDF), 5.847 chunk, DB 44 MB; ingest bổ sung 91 file mất
  92,5 phút, loại 3 PDF scan.
- Eval gold 155 câu: R@1 0.877, R@5 0.959, R@10 0.967, MRR 0.912, citation_hit 0.951; abstain dense
  0.5 = 0.091, end-to-end 0.758, false refusal 3.3%.
- Ask (qwen3:4b): ~10–20s/lượt, câu pháp lý dài cần timeout 300s. OCR synthetic Surya: CER 0.29%,
  ~111s/trang.

Gold tự sinh + lọc tay một phần, corpus công khai — **không phải benchmark**. Chi tiết + lệnh tạo
gold, eval, biểu đồ: [docs/rag-core/eval.md](docs/rag-core/eval.md).

## Kiểm tra

```powershell
uv run pytest -q
uv run ruff check src/rag-core scripts
uv run basedpyright src/rag-core
uv run python scripts/check_docs.py
```

## Giới hạn & roadmap

Chưa có reranker, ANN, version tài liệu, multi-user, Docker/CI. OCR chậm (~2 phút/trang) → chỉ chạy
nền; 1 PDF có trang scan bị loại khỏi corpus eval. Abstain: ngưỡng dense yếu trên kho lớn (0.09),
câu ngoài phạm vi "cùng chủ đề" lọt ~41%. Scan bảng 2 cột, chữ viết tay chưa hỗ trợ. Kiến trúc:
[docs/rag-core/index.md](docs/rag-core/index.md) mục 1.

## Tài liệu

[docs/rag-core/index.md](docs/rag-core/index.md) (mỗi module một file: index, pdf, markdown,
chunker, embedder, search, store, eval, answer, api, ocr, logging, formats); lịch sử
[CHANGELOG.md](CHANGELOG.md); quy ước code [AGENTS.md](AGENTS.md).
