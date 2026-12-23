# vietsmart-rag

[![CI](https://github.com/QuangMinh03042005/vietsmart-rag/actions/workflows/ci.yml/badge.svg)][ci]
[![License: MIT](https://img.shields.io/badge/license-MIT-green)][license]

Tra cứu tài liệu tiếng Việt: **hybrid search** (BM25 + dense + RRF) và **trả lời có trích dẫn** bằng
LLM local. Core là `src/rag-core`; thuật toán cốt lõi tự viết, không framework RAG.

## Trạng thái (v0.5.0)

- **Định dạng**: PDF text + OCR Surya (tuỳ chọn), DOCX, XLSX, PPTX, HTML, MD, CSV, TXT, EML.
- **Tìm kiếm**: bge-m3 + BM25 + RRF, SQLite, citation trang/Điều; reranker tuỳ chọn (mặc định tắt).
- **Trả lời**: LLM Ollama, retry/backoff + timeout; 2 lớp từ chối; FastAPI (upload nền, SSE) + CLI.
- **Eval**: gold_v3 193 câu (145 dương + 48 âm), retrieval + answer eval + judge local.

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
uv run rag-core --eval eval/gold_v3.json --split test --top-k 10
uv run rag-core-api                     # 127.0.0.1:8001 (Web UI tại /, Swagger tại /docs)
```

- Dữ liệu ở `data/rag-core/rag.db` (gitignore).
- **API** ([api.md](docs/rag-core/api.md)): CRUD + upload nền, job, `/v1/search`, `/v1/chat` SSE.
- **Docker** ([docker.md](docs/rag-core/docker.md)): `docker compose up -d --build` (nối Ollama
  host, tuỳ chọn `--profile ollama`, `--profile tagger`).
- **Chunk Tagger** ([tagger.md](docs/rag-core/tagger.md)): tích hợp `vietsmart-chunk-tagger` (14
  nhãn) qua `RAGCORE_TAGGER_URL`, backfill bằng `rag-core --retag`.
- **OCR** ([ocr.md](docs/rag-core/ocr.md)): extra `ocr`, Surya/llama.cpp,
  `RAGCORE_OCR_ENGINE=surya`.
- **Reranker** ([search.md](docs/rag-core/search.md)): `RAGCORE_RERANK_MODEL=...` (mặc định tắt).

## Kiến trúc

```mermaid
flowchart LR
  subgraph INGEST [Ingest]
    A["Nguồn đa định dạng"] --> B["reader + OCR"] --> C["chunker"] --> D["embedder bge-m3"]
  end
  subgraph QUERY [Truy vấn]
    UI["CLI / FastAPI"] --> H["hybrid search<br/>dense + BM25 → RRF"] --> RR["reranker + gate"] --> P["rag.py"] --> L["LLM Ollama"] --> ANS["answer + [n]"]
  end
  D --> DB[("SQLite<br/>vectors · BM25")]
  DB -.-> H
```

## Demo

![Demo CLI hỏi đáp](docs/rag-core/figures/demo_cli.png)

![Demo Web UI](docs/rag-core/figures/demo_ui.png)

## Số liệu thực đo (CPU)

- Corpus: 94 tài liệu sạch (37 HTML Wikipedia + 57 PDF), 5.234 chunk, DB 42 MB (sau khi lọc
  footnote/tham khảo HTML và dọn 5 bản trùng cũ).
- Retrieval gold_v3 193 câu: R@1 0.86, R@5 0.96, R@10 0.97, MRR 0.902, citation_hit 0.97; hard
  subset R@1 0.696, R@5 0.957; dense abstain 0.15.
- Answer eval gold_v3 (qwen3:4b CPU, timeout 300s, `--workers 2`, judge mẫu 40 câu; ~112 phút):
  abstain_recall 0.813, false_refusal 4,1%, cited_doc_hit 0.784, answer_contains 0.621,
  judge_correct 0.75; `llm_error_rate` 0%, p50 65,5s / p95 91,2s; hard subset abstain 0.933. Đo lại
  riêng 86 câu dương HTML sau khi bỏ footnote Wikipedia: `bad_citation` 21 → 0, `no_citation` 2 → 0,
  `cited_doc_hit` 0.726 → 0.940.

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

Chưa có reranker mặc định, ANN, version tài liệu, multi-user. OCR chậm (~2 phút/trang) → chỉ chạy
nền; 1 PDF có trang scan bị loại khỏi corpus eval. Answer eval còn 9/48 câu âm lọt, 6 false refusal
và 30/139 câu trích dẫn sai; judge chỉ chấm mẫu 40 câu và dùng `answer_contains` làm đáp án chuẩn.
Scan bảng 2 cột, chữ viết tay chưa hỗ trợ. Kiến trúc:
[docs/rag-core/index.md](docs/rag-core/index.md) mục 1.

## Tài liệu

[docs/rag-core/index.md](docs/rag-core/index.md) (mỗi module một file: index, pdf, markdown,
chunker, embedder, search, store, eval, answer, api, ocr, logging, formats, docker, tagger); lịch sử
[CHANGELOG.md](CHANGELOG.md); quy ước code [AGENTS.md](AGENTS.md).

[ci]: https://github.com/QuangMinh03042005/vietsmart-rag/actions/workflows/ci.yml
[license]: LICENSE
