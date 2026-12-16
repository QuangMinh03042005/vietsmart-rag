# rag-core — tổng quan pipeline

Service tra cứu tài liệu PDF text tiếng Việt. Thuật toán cốt lõi (tách markdown, chunking, BM25,
cosine, RRF) tự viết, không dùng framework RAG.

## 1. Luồng dữ liệu

```text
PDF
 └─ pdf.read_pdf_pages()          pymupdf4llm, page_chunks=True
     └─ list[PageText]            (page_no, markdown), page_no 1-based
         └─ markdown.parse_page() tách block bằng dòng trống + tự phân loại
             └─ list[Block]       chapter | article | clause | heading | table | paragraph
                 └─ chunker.chunk_document()   state machine theo Chương/Điều
                     └─ list[Chunk]            text + page_from/page_to + section_path
                         └─ chunker.build_embed_text()  thêm tiêu đề + vị trí
                             └─ embedder.embed()        bge-m3, float32, L2 norm
```

## 2. Đọc gì khi nào

| Muốn hiểu                                                 | Đọc                              |
| --------------------------------------------------------- | -------------------------------- |
| Vì sao extract ra markdown như vậy, xử lý PDF scan ra sao | [pdf.md](pdf.md)                 |
| Vì sao phải tự parse markdown, 6 loại block               | [markdown.md](markdown.md)       |
| Chunk được cắt theo quy tắc nào, ví dụ thật               | [chunker.md](chunker.md)         |
| Model nào, chi phí, vector lưu thế nào                    | [embedder.md](embedder.md)       |
| Chuẩn hoá tiếng Việt (NFC, bỏ dấu, tokenize)              | doctest trong `rag_core/text.py` |
| Cấu hình                                                  | mục 4 bên dưới                   |

## 3. Module

| File                                                                        | Vai trò                                         | Docs                       |
| --------------------------------------------------------------------------- | ----------------------------------------------- | -------------------------- |
| `rag_core/config.py`                                                        | đọc env `RAGCORE_*`, singleton `get_settings()` | mục 4                      |
| `rag_core/text.py`                                                          | NFC, bỏ dấu, tokenize, `is_all_caps`            | doctest                    |
| `rag_core/pdf.py`                                                           | PDF → `list[PageText]`                          | [pdf.md](pdf.md)           |
| `rag_core/markdown.py`                                                      | markdown → `list[Block]`                        | [markdown.md](markdown.md) |
| `rag_core/chunker.py`                                                       | block → `list[Chunk]`                           | [chunker.md](chunker.md)   |
| `rag_core/embedder.py`                                                      | text → vector                                   | [embedder.md](embedder.md) |
| `rag_core/index.py`                                                         | BM25 + cosine + RRF, xếp hạng kết quả           | [search.md](search.md)     |
| `rag_core/embedcache.py`                                                    | cache vector theo hash nội dung                 | [search.md](search.md)     |
| `rag_core/dump.py`                                                          | xuất chunk ra JSON/Markdown để review           | [chunker.md](chunker.md)   |
| `rag_core/schema.py`                                                        | DDL, `SCHEMA_VERSION`, migrations               | [store.md](store.md)       |
| `rag_core/models.py`                                                        | `DocumentRow`, `NewDocument`, `StoreStats`      | [store.md](store.md)       |
| `rag_core/store.py`                                                         | SQLite: documents/chunks/vectors, thread-local  | [store.md](store.md)       |
| `rag_core/rag.py`                                                           | retrieve → prompt → answer + citation           | [answer.md](answer.md)     |
| `rag_core/llm.py`                                                           | client OpenAI-compatible, SSE tự parse          | [answer.md](answer.md)     |
| `rag_core/eval.py`                                                          | Recall@k, MRR, abstain, citation_hit trên gold  | [eval.md](eval.md)         |
| `rag_core/ingest.py`                                                        | một lần ingest dùng chung CLI + API             | [store.md](store.md)       |
| `rag_core/schemas.py`                                                       | pydantic model cho HTTP                         | [api.md](api.md)           |
| `rag_core/service.py`                                                       | `Corpus` + snapshot nguyên tử cho API           | [api.md](api.md)           |
| `rag_core/api/`                                                             | router health/documents/search/chat             | [api.md](api.md)           |
| `rag_core/main.py`                                                          | entrypoint FastAPI (`app`, `run`)               | [api.md](api.md)           |
| `rag_core/ocr/`                                                             | Surya engine, hợp đồng OcrLine, factory         | [ocr.md](ocr.md)           |
| `rag_core/logging.py`                                                       | setup logging (stderr + file, JSON tuỳ chọn)    | [logging.md](logging.md)   |
| `rag_core/reader.py`                                                        | chọn reader theo pdf/docx/xlsx                  | [formats.md](formats.md)   |
| `rag_core/docx.py`                                                          | DOCX → markdown (heading/bảng)                  | [formats.md](formats.md)   |
| `rag_core/xlsx.py`                                                          | XLSX → markdown (mỗi sheet 1 "trang")           | [formats.md](formats.md)   |
| `rag_core/pptx.py`, `html.py`, `md.py`, `csv_reader.py`, `txt.py`, `eml.py` | các định dạng văn bản khác                      | [formats.md](formats.md)   |
| `rag_core/cli.py`                                                           | chạy thử trên PDF thật                          | mục 5                      |

## 4. Cấu hình (biến môi trường)

| Biến                        | Mặc định                        | Ý nghĩa                          |
| --------------------------- | ------------------------------- | -------------------------------- |
| `RAGCORE_DATA_DIR`          | `<repo>/data/rag-core`          | nơi chứa `md/` và `pdfs/`        |
| `RAGCORE_EMBED_MODEL`       | `BAAI/bge-m3`                   | đổi model phải re-embed toàn bộ  |
| `RAGCORE_EMBED_DEVICE`      | `cpu`                           | `cuda` nếu có GPU                |
| `RAGCORE_EMBED_BATCH`       | `16`                            | tăng 32 nếu RAM dư, giảm nếu OOM |
| `RAGCORE_MAX_CHUNK_CHARS`   | `1200`                          | ≈ 400 token bge-m3               |
| `RAGCORE_CHUNK_OVERLAP`     | `150`                           | overlap giữa 2 chunk liền kề     |
| `RAGCORE_MIN_CHUNK_CHARS`   | `30`                            | chunk ngắn hơn bị bỏ             |
| `RAGCORE_LLM_BASE_URL`      | `http://localhost:11434/v1`     | Ollama/LM Studio/DeepSeek/OpenAI |
| `RAGCORE_LLM_API_KEY`       | rỗng                            | không gửi header nếu rỗng        |
| `RAGCORE_LLM_MODEL`         | `qwen3:4b-instruct-2507-q4_K_M` | model local đã test              |
| `RAGCORE_LLM_TIMEOUT`       | `60`                            | giây                             |
| `RAGCORE_LLM_TEMPERATURE`   | `0.1`                           | giữ thấp để bám ngữ cảnh         |
| `RAGCORE_ANSWER_MIN_DENSE`  | `0.5`                           | ngưỡng từ chối trước khi gọi LLM |
| `RAGCORE_MAX_CONTEXT_CHARS` | `6000`                          | cắt ngữ cảnh đưa vào prompt      |

## 5. Lệnh chạy

```bash
# cài một lần (editable, dùng .venv ở root)
uv sync

# 1) nạp tài liệu vào SQLite (bỏ qua file đã nạp; --force để thay bản cũ)
uv run rag-core --ingest
uv run rag-core --ingest "data/raw/pdf/6656-QĐ-UBND ngày 08.10.2026.pdf" --force

# 2) truy vấn trên corpus đã nạp (đọc từ data/rag-core/rag.db)
uv run rag-core --search "thời hạn bảo vệ bí mật nhà nước" --top-k 5
uv run rag-core --eval src/rag-core/eval/questions.json --top-k 10 --show 0
uv run rag-core --ask "Thời hạn bảo vệ bí mật nhà nước là bao lâu?"
uv run rag-core --ask "Ai có thẩm quyền gia hạn?" --stream
rag-core --ocr "scan.pdf" --show 3   # cần RAGCORE_OCR_ENGINE=surya
rag-core --clean-pages               # xoá data/rag-core/pages/

# 5) corpus + gold eval
uv run python scripts/fetch_corpus.py --limit 100
uv run rag-core --ingest data/raw/corpus
uv run python scripts/make_gold.py --num 100
uv run python scripts/filter_gold.py src/rag-core/eval/gold_v2.json --force
uv run python scripts/annotate_gold.py src/rag-core/eval/gold_v2.json --force
uv run python scripts/tune_abstain.py       # quét ngưỡng weak_match + biểu đồ
uv run python scripts/eval_answer.py        # abstain end-to-end (cần Ollama)
uv run rag-core --eval src/rag-core/eval/gold_v2.json --split test --top-k 10
uv run python scripts/plot_eval.py          # biểu đồ → docs/rag-core/figures/

# 4) HTTP API (Swagger: http://127.0.0.1:8001/docs)
uv run rag-core-api

# 3) xem chunk chưa cần DB (preview)
uv run rag-core --show 2
uv run rag-core --save-md
uv run rag-core --save-chunks --show 0   # ghi data/rag-core/chunks/ để review
uv run rag-core --embed --show 0

# không cài thì đứng ở src/rag-core
uv run python -m rag_core.cli --ingest

# kiểm tra
uv run pytest src/rag-core/tests -q
uv run ruff check src/rag-core
```

## 6. Số liệu thực đo

Bộ dữ liệu: 7 PDF QĐ-UBND TP.HCM trong `data/raw/pdf`, tháng 12/2026.

| Chỉ số                              | Giá trị                                                    |
| ----------------------------------- | ---------------------------------------------------------- |
| Tổng chunk                          | 98                                                         |
| Quy chế 27 trang                    | 71 chunk, 26/26 Điều được nhận đúng                        |
| Thời gian parse + chunk 7 file      | 11.7s                                                      |
| Ký tự marker rác còn trong chunk    | 0                                                          |
| Test                                | 117 passed, ruff sạch, basedpyright 0 lỗi                  |
| Ingest 7 PDF lần đầu / lần sau      | 14.7s / 0.0s (bỏ qua theo sha256)                          |
| `--ask` với Ollama qwen3:4b         | 26.8s/lượt (gồm nạp model), trả lời đúng Điều 16/17        |
| SQLite sau ingest 7 PDF             | 7 tài liệu, 98 chunk, 1.07 MB                              |
| Corpus evalu                        | 99 tài liệu, 5.847 chunk (42 Wikipedia + 57 PDF)           |
| Eval gold_v2 (155 câu: 122 + 33 âm) | Recall@1 0.88, Recall@5 0.96, MRR 0.912, citation_hit 0.95 |
| Abstain                             | dense 0.09, end-to-end 0.76, false refusal 3.3%            |

## 7. Chưa có (v3)

Reranker, ANN, `doc_versions`, collections/multi-user, Docker/CI, 2 cột/bảng trong scan, chữ viết
tay, OCR cho PDF có trang scan.
