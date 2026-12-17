# vietsmart-rag

[![CI](https://github.com/QuangMinh03042005/vietsmart-rag/actions/workflows/ci.yml/badge.svg)][ci]
[![License: MIT](https://img.shields.io/badge/license-MIT-green)][license]

Tra cứu tài liệu tiếng Việt: **hybrid search** (BM25 + dense + RRF) và **trả lời có trích dẫn** bằng
LLM local. Core là `src/rag-core`; thuật toán cốt lõi tự viết, không framework RAG.

## Trạng thái (v0.4.0)

- **Định dạng**: PDF text + OCR Surya (tuỳ chọn, extra `ocr`), DOCX, XLSX, PPTX, HTML, MD, CSV, TXT,
  EML.
- **Tìm kiếm**: bge-m3 + BM25 tự viết + RRF; reranker CrossEncoder tuỳ chọn (mặc định tắt); lưu
  SQLite; citation kèm trang/Điều.
- **Trả lời**: LLM OpenAI-compatible (Ollama), retry/backoff + timeout cấu hình; 2 lớp từ chối
  (dense/rerank + LLM `KHÔNG_TÌM_THẤY`).
- **API/CLI**: FastAPI `rag-core-api` (upload nền, job, SSE); CLI `rag-core`; gold_v3 193 câu (145
  dương + 48 âm) trên 99 tài liệu / 5.847 chunk; answer eval có judge local.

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
uv run rag-core --eval src/rag-core/eval/gold_v3.json --split test --top-k 10
uv run rag-core-api                     # 127.0.0.1:8001, Swagger /docs
```

- Dữ liệu ở `data/rag-core/rag.db` (gitignore).
- **API** ([api.md](docs/rag-core/api.md)): CRUD tài liệu + upload (multipart, `?background=true`),
  job, `/v1/search`, `/v1/chat` (SSE), `/health`, `/v1/stats`.
- **OCR** ([ocr.md](docs/rag-core/ocr.md)): `uv sync --extra ocr`; tải `llama-server` bằng
  `scripts/setup_llama_cpp.py`; đặt `RAGCORE_LLAMA_SERVER` + `RAGCORE_OCR_ENGINE=surya`; chạy
  `rag-core --ocr file.pdf`.
- **Reranker** ([search.md](docs/rag-core/search.md)): `RAGCORE_RERANK_MODEL=...` để bật; không đạt
  gate CPU nên mặc định tắt.

## Kiến trúc

![Kiến trúc vietsmart-rag](docs/rag-core/figures/architecture.svg)

## Demo

![Demo CLI hỏi đáp](docs/rag-core/figures/demo_cli.png)

_Đầu ra thực tế từ `rag-core --ask` với `qwen3:4b` local._

## Số liệu thực đo (CPU)

- Corpus: 99 tài liệu (42 Wikipedia + 57 PDF), 5.847 chunk, DB 44 MB; ingest bổ sung 91 file mất
  92,5 phút, loại 3 PDF scan.
- Eval gold_v3 193 câu: R@1 0.848, R@5 0.959, R@10 0.972, MRR 0.894, citation_hit 0.959; hard subset
  (23 dương + 15 âm) R@1 0.696, R@5 0.957; dense abstain 0.125.
- Answer eval gold_v3 (qwen3:4b local CPU, top_k 5, timeout 300s, `--workers 2`, judge mẫu 40 câu;
  193 câu + 40 judge ~112 phút): abstain_recall 0.813, false_refusal 4,1%, cited_doc_hit 0.784,
  answer_contains 0.621, judge_correct 0.75 (30/40); `llm_error_rate` 0%, p50 65,5s / p95 91,2s.
  Hard subset (23 dương + 15 âm): abstain 0.933, false refusal 0.043. Lỗi chính: 30/139 câu trích
  dẫn sai (`bad_citation` dùng `[n]` > top_k, sai rank, không trích), 9/48 câu âm lọt, 6 false
  refusal. OCR synthetic Surya: CER 0.29%, ~111s/trang.

Gold tự sinh + lọc tay một phần, corpus công khai — **không phải benchmark**. Chi tiết + lệnh tạo
gold, answer eval, biểu đồ: [docs/rag-core/eval.md](docs/rag-core/eval.md).

## Kiểm tra

```powershell
uv run pytest -q
uv run ruff check src/rag-core scripts
uv run basedpyright src/rag-core
uv run python scripts/check_docs.py
```

## Giới hạn & roadmap

Chưa có reranker mặc định, ANN, version tài liệu, multi-user, Docker. OCR chậm (~2 phút/trang) → chỉ
chạy nền; 1 PDF có trang scan bị loại khỏi corpus eval. Answer eval còn 9/48 câu âm lọt, 6 false
refusal và 30/139 câu trích dẫn sai; judge chỉ chấm mẫu 40 câu và dùng `answer_contains` làm đáp án
chuẩn. Scan bảng 2 cột, chữ viết tay chưa hỗ trợ. Kiến trúc:
[docs/rag-core/index.md](docs/rag-core/index.md) mục 1.

## Tài liệu

[docs/rag-core/index.md](docs/rag-core/index.md) (mỗi module một file: index, pdf, markdown,
chunker, embedder, search, store, eval, answer, api, ocr, logging, formats); lịch sử
[CHANGELOG.md](CHANGELOG.md); quy ước code [AGENTS.md](AGENTS.md).

[ci]: https://github.com/QuangMinh03042005/vietsmart-rag/actions/workflows/ci.yml
[license]: LICENSE
