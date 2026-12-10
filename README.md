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

## Yêu cầu

- Python 3.12 (repo đã có `.venv`)
- Ollama local với `qwen3:4b-instruct-2507-q4_K_M` (cho chat)
- Lần đầu chạy sẽ tải bge-m3 (~2.3GB) từ Hugging Face

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

`requirements.txt` cài package `rag-core` ở chế độ editable (kèm pymupdf4llm, sentence-transformers,
fastapi, httpx) và dev tools (pytest, ruff).

## Cấu hình

```powershell
Copy-Item .env.example .env
```

Mặc định: Ollama `http://localhost:11434/v1`, model `qwen3:4b-instruct-2507-q4_K_M`, ngưỡng từ chối
`0.5`, API key tắt. Bảng đầy đủ: `docs/rag-core/index.md` mục 4.

## Nạp tài liệu

```powershell
rag-core --ingest                        # toàn bộ data/raw/pdf
rag-core --ingest "duong/dan/file.pdf"   # một file
rag-core --ingest --force                # nạp lại, thay bản cũ
```

Trùng sha256 thì bỏ qua; dữ liệu ở `data/rag-core/rag.db` (đã gitignore).

## CLI

```powershell
rag-core --search "thời hạn bảo vệ bí mật nhà nước" --top-k 5
rag-core --ask "Thời hạn bảo vệ bí mật nhà nước là bao lâu?"
rag-core --ask "Ai có thẩm quyền gia hạn?" --stream
rag-core --eval src/rag-core/eval/questions.json --top-k 10
rag-core --show 2        # preview chunk, chưa cần DB
```

## API

```powershell
rag-core-api             # http://127.0.0.1:8001, Swagger ở /docs
```

| Method | Path                                                               |
| ------ | ------------------------------------------------------------------ |
| GET    | `/health`, `/v1/stats`                                             |
| POST   | `/v1/documents` (multipart), `/v1/search`, `/v1/chat` (hỗ trợ SSE) |
| GET    | `/v1/documents`, `/v1/documents/{id}`, `/v1/documents/{id}/chunks` |
| DELETE | `/v1/documents/{id}`                                               |

Chi tiết request/response, mã lỗi, auth: `docs/rag-core/api.md`.

## Kiến trúc

```text
PDF ─ pdf.py ─ markdown.py ─ chunker.py ─ embedder.py ─ store.py (SQLite)
                                                    │
câu hỏi ─ embedder ─ index.py (BM25 + cosine + RRF) ─┴─ rag.py ─ llm.py (OpenAI-compatible) ─ answer + citation
```

Docs từng module: `docs/rag-core/` (index, pdf, markdown, chunker, embedder, search, store, eval,
answer, api).

## Số liệu thực đo (7 PDF QĐ-UBND TP.HCM, 98 chunk, CPU)

| Chỉ số                                          | Giá trị                                                                      |
| ----------------------------------------------- | ---------------------------------------------------------------------------- |
| Ingest lần đầu / lần sau                        | 14.7s / 0.0s (bỏ qua theo sha256)                                            |
| DB sau ingest                                   | 1.07 MB                                                                      |
| Search từ DB                                    | 6.1s lần đầu (phần lớn là nạp bge-m3), ~0.03–0.05s/truy vấn khi model đã nạp |
| Eval 21 câu (18 trả lời được + 3 ngoài phạm vi) | Recall@1 1.00, MRR 1.000, abstain 0.00                                       |
| Ask với qwen3:4b                                | 26.8s/lượt (CLI, gồm nạp model), trả lời đúng Điều 16/17                     |
| Test                                            | 84 passed, ruff sạch                                                         |

Các số này đo trên **bộ câu hỏi tự soạn, corpus nhỏ** — không phải benchmark.

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m pytest src/rag-core/tests -q
.\.venv\Scripts\python.exe -m ruff check src/rag-core
.\.venv\Scripts\python.exe scripts/check_docs.py
npx --yes prettier@3 --check "docs/**/*.md" "AGENTS.md"
```

## Giới hạn v1 → roadmap v2

- Chỉ PDF **có text layer**; chưa OCR, DOCX/XLSX/PPTX.
- Chưa reranker; RRF chỉ trộn 2 tín hiệu; ANN chưa cần ở quy mô này.
- Ingest đồng bộ, một process; chưa job queue, chưa multi-user.
- Chưa version tài liệu (bản mới thay bản cũ), chưa collections.
- Header 2 cột của một số văn bản (vd QĐ 4257) bị đọc lẫn — sẽ xử lý ở tầng đa định dạng.
- Chưa Docker/CI.
