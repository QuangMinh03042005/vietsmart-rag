# vietsmart-rag

Tra cứu tài liệu PDF text tiếng Việt: **hybrid search** (BM25 + dense + RRF) và **trả lời có trích
dẫn** bằng LLM chạy local. v1 nằm trong microservice `src/rag-core`; thuật toán cốt lõi tự viết,
không dùng framework RAG.

## v1 có gì

| Thành phần                                                       | Trạng thái |
| ---------------------------------------------------------------- | ---------- |
| PDF text layer → markdown → block → chunk theo Chương/Điều/Khoản | xong       |
| Embedding bge-m3 + cache vector                                  | xong       |
| BM25 tự viết + cosine + RRF                                      | xong       |
| SQLite: documents / chunks / chunk_vectors                       | xong       |
| Eval 21 câu (Recall@k, MRR, abstain)                             | xong       |
| Trả lời + citation + 2 lớp từ chối                               | xong       |
| CLI + FastAPI                                                    | xong       |

Lịch sử thay đổi: [CHANGELOG.md](CHANGELOG.md).

## Yêu cầu

- Python 3.12 và **uv ≥ 0.13**
- Ollama local với `qwen3:4b-instruct-2507-q4_K_M` (cho chat)
- Lần đầu chạy sẽ tải bge-m3 (~2.3GB) từ Hugging Face

## Cài đặt

```powershell
uv sync
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

`uv sync` tạo `.venv`, cài `rag-core` editable cùng deps của nó và dev tools (pytest, ruff) theo
`uv.lock`. Không dùng pip/requirements.txt; version của torch/transformers/sentence-transformers
được pin trong `src/rag-core/pyproject.toml`.

## Cấu hình

```powershell
Copy-Item .env.example .env
```

Mặc định: Ollama `http://localhost:11434/v1`, model `qwen3:4b-instruct-2507-q4_K_M`, ngưỡng từ chối
`0.5`, API key tắt. Bảng đầy đủ: `docs/rag-core/index.md` mục 4.

## Nạp tài liệu

```powershell
uv run rag-core --ingest                        # toàn bộ data/raw/pdf
uv run rag-core --ingest "duong/dan/file.pdf"   # một file
uv run rag-core --ingest --force                # nạp lại, thay bản cũ
```

Trùng sha256 thì bỏ qua; dữ liệu ở `data/rag-core/rag.db` (đã gitignore).

## CLI

```powershell
uv run rag-core --search "thời hạn bảo vệ bí mật nhà nước" --top-k 5
uv run rag-core --ask "Thời hạn bảo vệ bí mật nhà nước là bao lâu?"
uv run rag-core --ask "Ai có thẩm quyền gia hạn?" --stream
uv run rag-core --eval src/rag-core/eval/questions.json --top-k 10
uv run rag-core --show 2        # preview chunk, chưa cần DB
```

## API

```powershell
uv run rag-core-api             # http://127.0.0.1:8001, Swagger ở /docs
```

| Method | Path                                                               |
| ------ | ------------------------------------------------------------------ |
| GET    | `/health`, `/v1/stats`                                             |
| POST   | `/v1/documents` (multipart), `/v1/search`, `/v1/chat` (hỗ trợ SSE) |
| GET    | `/v1/documents`, `/v1/documents/{id}`, `/v1/documents/{id}/chunks` |
| DELETE | `/v1/documents/{id}`                                               |

Chi tiết request/response, mã lỗi, auth: `docs/rag-core/api.md`.

## OCR (tuỳ chọn)

PDF scan cần cài thêm engine:

```powershell
uv sync --extra ocr
uv run python scripts/setup_llama_cpp.py --dest tools/llama
# đặt RAGCORE_LLAMA_SERVER=<repo>\tools\llama\llama-server.exe
# bật OCR: RAGCORE_OCR_ENGINE=surya
uv run python scripts/ocr_eval.py --pages 6   # CER/WER synthetic
rag-core --ocr "<file-scan>.pdf" --show 3
# qua API nên dùng job nền: POST /v1/documents?background=true → GET /v1/jobs/{id}
```

- Dùng Surya 2.5 (GGUF, OpenRAIL-M weights); lần đầu tải ~1.4GB model.
- Đo synthetic: CER **0.29%**, ~**111s/trang** trên CPU (AMD iGPU, không CUDA) → phù hợp chạy
  nền/CLI, chưa phù hợp upload đồng bộ qua API.
- Chi tiết + giới hạn: [docs/rag-core/ocr.md](docs/rag-core/ocr.md).

## Kiến trúc

```text
PDF ─ pdf.py ─ markdown.py ─ chunker.py ─ embedder.py ─ store.py (SQLite)
                                                    │
câu hỏi ─ embedder ─ index.py (BM25 + cosine + RRF) ─┴─ rag.py ─ llm.py (OpenAI-compatible) ─ answer + citation
```

Docs từng module: `docs/rag-core/` (index, pdf, markdown, chunker, embedder, search, store, eval,
answer, api).

## Số liệu thực đo (99 tài liệu / 5.847 chunk, CPU)

| Chỉ số                                                  | Giá trị                                                                        |
| ------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Corpus eval                                             | 99 tài liệu (42 Wikipedia + 57 PDF pháp lý), 5.847 chunk, DB 44 MB             |
| Ingest bổ sung 91 file                                  | 92,5 phút (thêm 78 tài liệu, 3 PDF scan bị loại)                               |
| Ingest lại 50 PDF (đổi tiêu đề)                         | 58,5 phút                                                                      |
| Search từ DB                                            | ~6s lần đầu (phần lớn là nạp bge-m3), ~0.03–0.05s/truy vấn khi model đã nạp    |
| Eval gold 155 câu (122 trả lời được + 33 ngoài phạm vi) | Recall@1 0.877, Recall@5 0.959, Recall@10 0.967, MRR 0.912, citation_hit 0.951 |
| Abstain                                                 | dense 0.5: 0.091; end-to-end (dense + LLM): 0.758; false refusal 3.3%          |
| Ask với qwen3:4b                                        | ~10–20s/lượt; 10/122 câu pháp lý dài cần timeout 300s                          |
| Test                                                    | 117 passed, ruff sạch                                                          |
| OCR synthetic (Surya)                                   | CER 0.29%, ~111s/trang trên CPU                                                |

Các số này đo trên **gold tự sinh + lọc tay một phần, corpus công khai** — không phải benchmark.

## Log

- Mặc định: stderr + `data/rag-core/logs/rag-core.log` (xoay vòng 5MB × 3), level INFO.
- `RAGCORE_LOG_LEVEL=debug`, `RAGCORE_LOG_JSON=true`; CLI có `--log-level`.
- Không log nội dung tài liệu/prompt/câu hỏi/API key. Chi tiết:
  [docs/rag-core/logging.md](docs/rag-core/logging.md).

## Dữ liệu & eval

```powershell
uv run python scripts/fetch_corpus.py --limit 100   # Wikipedia + manifest URL
uv run rag-core --ingest data/raw/corpus
uv run python scripts/make_gold.py --num 100        # cần Ollama
uv run python scripts/filter_gold.py src/rag-core/eval/gold_v2.json --force
uv run python scripts/annotate_gold.py src/rag-core/eval/gold_v2.json --force
uv run rag-core --eval src/rag-core/eval/gold_v2.json --split test --top-k 10
uv run python scripts/eval_answer.py                # abstain end-to-end, cần Ollama
```

Gold tự sinh đã dọn 22 câu sai/trùng (biên bản ở `src/rag-core/eval/gold_drop.json`); phần còn lại
vẫn nên đọc lại khi trích số. Chi tiết: [docs/rag-core/eval.md](docs/rag-core/eval.md).

## Kiểm tra

```powershell
uv run pytest src/rag-core/tests -q
uv run ruff check src/rag-core
uv run basedpyright src/rag-core
uv run python scripts/check_docs.py
npx --yes prettier@3 --check "docs/**/*.md" "AGENTS.md"
```

## Giới hạn v1 → roadmap v2

- Chỉ PDF **có text layer**; chưa OCR, DOCX/XLSX/PPTX.
- Chưa reranker; RRF chỉ trộn 2 tín hiệu; ANN chưa cần ở quy mô này.
- Ingest đồng bộ, một process; chưa job queue, chưa multi-user.
- Chưa version tài liệu (bản mới thay bản cũ), chưa collections.
- Header 2 cột của một số văn bản (vd QĐ 4257) bị đọc lẫn — sẽ xử lý ở tầng đa định dạng.
- Chưa Docker/CI.
