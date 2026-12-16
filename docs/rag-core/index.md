# rag-core — tổng quan pipeline

Service tra cứu tài liệu tiếng Việt; thuật toán cốt lõi (tách markdown, chunking, BM25, cosine, RRF)
tự viết, không framework RAG.

## 1. Luồng dữ liệu

```text
tài liệu ─ reader (pdf/docx/xlsx/pptx/html/md/csv/txt/eml) ─ list[PageText] (page_no, markdown)
  └─ markdown.parse_page() ─ list[Block] (chapter|article|clause|heading|table|paragraph)
      └─ chunker.chunk_document() ─ list[Chunk] (text, page_from/page_to, section_path)
          └─ chunker.build_embed_text() ─ embedder.embed() (bge-m3, float32, L2) ─ store (SQLite)
câu hỏi ─ embedder ─ index.search() (BM25 + cosine + RRF) ─ rag.answer() ─ llm.chat() ─ citation
```

## 2. Module → docs

Bảng code → docs ở [AGENTS.md](../../AGENTS.md) mục Tài liệu (cùng quy tắc docs ở đó).

## 3. Cấu hình (biến môi trường)

- `RAGCORE_DATA_DIR=<repo>/data/rag-core` — chứa `rag.db`, `md/`, `pages/`, `logs/`.
- `RAGCORE_EMBED_MODEL=BAAI/bge-m3` (đổi phải re-embed toàn bộ), `RAGCORE_EMBED_DEVICE=cpu` (`cuda`
  nếu GPU), `RAGCORE_EMBED_BATCH=16` (32 nếu dư RAM).
- `RAGCORE_MAX_CHUNK_CHARS=1200` (≈ 400 token bge-m3), `RAGCORE_CHUNK_OVERLAP=150`,
  `RAGCORE_MIN_CHUNK_CHARS=30` (chunk ngắn hơn bị bỏ).
- `RAGCORE_LLM_BASE_URL=http://localhost:11434/v1` (Ollama/OpenAI-compatible), `RAGCORE_LLM_API_KEY`
  rỗng = không gửi header, `RAGCORE_LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M`,
  `RAGCORE_LLM_TIMEOUT=60` giây (câu pháp lý dài cần 300), `RAGCORE_LLM_TEMPERATURE=0.1`.
- `RAGCORE_ANSWER_MIN_DENSE=0.5` (ngưỡng từ chối trước LLM), `RAGCORE_MAX_CONTEXT_CHARS=6000`.
- `RAGCORE_OCR_ENGINE=none` (`surya` để bật OCR, extra `ocr`), `RAGCORE_LLAMA_SERVER` rỗng (đường
  dẫn `llama-server.exe`).
- `RAGCORE_LOG_LEVEL=INFO`, `RAGCORE_LOG_JSON=0`, `RAGCORE_LOG_FILE` (file xoay vòng) — xem
  [logging.md](logging.md).

## 4. Lệnh chạy

```bash
uv sync
uv run rag-core --ingest data/raw/pdf     # --force nạp lại; trùng sha256 bỏ qua
uv run rag-core --ingest data/raw/corpus  # corpus eval (Wikipedia + PDF)
uv run rag-core --search "thời hạn bảo vệ bí mật nhà nước" --top-k 5
uv run rag-core --ask "Thời hạn bảo vệ bí mật nhà nước là bao lâu?" --stream
uv run rag-core --eval src/rag-core/eval/gold_v2.json --split test --top-k 10
uv run rag-core --show 2                  # preview chunk, chưa cần DB
rag-core --ocr "scan.pdf" --show 3        # cần RAGCORE_OCR_ENGINE=surya; --clean-pages xoá ảnh
uv run rag-core-api                       # http://127.0.0.1:8001, Swagger /docs
uv run pytest -q && uv run ruff check src/rag-core scripts
# corpus/gold/eval scripts + biểu đồ: xem [eval.md](eval.md) mục 2–3 và lệnh plot_eval.py
```

## 5. Số liệu thực đo

- Corpus eval: 99 tài liệu (42 Wikipedia + 57 PDF), 5.847 chunk, DB 44 MB; ingest bổ sung 91 file
  mất 92,5 phút; ingest lại 50 PDF 58,5 phút.
- Gold 155 câu (122 dương + 33 âm): R@1 0.877, R@5 0.959, R@10 0.967, MRR 0.912, citation_hit 0.951
  (bảng theo split: [eval.md](eval.md) mục 4).
- Abstain: dense 0.5 = 0.091; end-to-end 0.758; false refusal 3,3%.
- Test: 117 passed; ruff sạch; basedpyright 0 lỗi.

## 6. Chưa có (v3+)

Reranker, ANN, `doc_versions`, collections/multi-user, Docker/CI, bảng 2 cột/chữ viết tay trong
scan, OCR cho PDF có trang scan.
