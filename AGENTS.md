# AGENTS.md — vietsmart-rag

Hệ thống tra cứu tài liệu thông minh, cá nhân nhưng hướng production. Microservice hiện tại:
`src/rag-core` (RAG core).

## Phạm vi v1 (không tự mở rộng)

- PDF **có text layer**, tiếng Việt. Không OCR, không DOCX/XLSX.
- Core trước: text → chunk → embed. DB, search index, API làm ở bước sau.
- Cấm dùng framework RAG (LangChain, LlamaIndex, hay tương tự). Thuật toán cốt lõi (chunking, BM25,
  cosine, RRF, prompt) **tự viết**.
- Thư viện được phép: `pymupdf4llm` (parse), `sentence-transformers` (chạy model),
  `fastapi`/`uvicorn`, `httpx`, `pytest`, `ruff`, `numpy`, `python-docx`, `openpyxl`, `python-pptx`,
  `lxml`, `matplotlib` (dev). Thêm dependency mới → hỏi trước.
- Quản lý dependency bằng **uv**: workspace ở root, member `src/rag-core`; commit `uv.lock`. Không
  dùng pip hay `requirements.txt`. `torch`, `transformers`, `sentence-transformers` pin cứng
  (`transformers==5.17.0` vì Surya 2.5 cần < 5.18). OCR nằm trong extra `ocr`, không kéo vào base.

## Quy ước đặt tên

| Loại              | Quy ước                                  | Ví dụ                                                                               |
| ----------------- | ---------------------------------------- | ----------------------------------------------------------------------------------- |
| Thư mục/package   | snake_case, chữ thường                   | `app/`                                                                              |
| Module            | snake_case, danh từ theo vai trò (số ít) | `text.py`, `chunker.py`, `embedder.py`, `store.py`, `index.py`, `rag.py`, `main.py` |
| Hàm               | động từ + đối tượng                      | `chunk_pages`, `embed_texts`, `search_chunks`, `build_prompt`                       |
| Hàm private       | `_` + động từ                            | `_split_at_khoan`, `_strip_markdown`                                                |
| Class / dataclass | PascalCase, danh từ số ít                | `Chunk`, `PageText`, `SearchHit`, `Citation`                                        |
| Hằng số           | UPPER_SNAKE                              | `MAX_CHUNK_CHARS`, `RRF_K`, `BM25_K1`                                               |
| Biến              | snake_case, đủ nghĩa                     | `page_from`, `score_dense`, `section_path`                                          |
| Env var           | `RAGCORE_` + UPPER_SNAKE                 | `RAGCORE_DB_PATH`                                                                   |
| Test              | `test_<hành_vi>_<điều_kiện>`             | `test_chunk_keeps_table_intact`                                                     |

Viết tắt chỉ dùng khi là thuật ngữ: `pdf`, `md`, `bm25`, `rrf`, `tf`, `idf`, `df`, `k1`, `b`,
`top_k`. Tên định danh (module, hàm, biến, class) dùng **tiếng Anh**; comment, docstring, thông báo
lỗi dùng **tiếng Việt**.

## Kiểu dữ liệu (bắt buộc)

- Mọi tham số và giá trị trả về đều có type hint, kể cả `-> None`.
- Python 3.12: dùng `list[Chunk]`, `str | None`, `dict[str, int]`. Cấm `List`, `Optional`, `Dict`,
  `Union` từ `typing`.
- Đối tượng miền: `@dataclass(frozen=True, slots=True)`. Dữ liệu qua HTTP (giai đoạn sau): pydantic
  model.
- `Any` chỉ ở biên parse dữ liệu ngoài (`markdown`, `pdf`) và phải có comment lý do.
- Trả nhiều giá trị → dataclass, không trả tuple dài hơn 2.
- Không mutate tham số. Hàm trong `text.py`/`chunker.py` là hàm thuần (không I/O).

## Code style

- `ruff format` + `ruff check` phải sạch trước khi kết thúc việc:
  - `uv run ruff format src/rag-core`
  - `uv run ruff check --fix src/rag-core`
- Hàm ≤ 50 dòng, file ≤ 300 dòng, lồng ≤ 3 cấp. Vượt → tách hàm.
- Không global mutable state; singleton lười qua `get_embedder()`, `get_settings()`.
- Log bằng `logging`, không `print` (chỉ CLI `rag_core/cli.py` và `scripts/` được print). Gọi
  `setup_logging` ở CLI/API; sự kiện nghiệp vụ ở INFO (`%s` lazy). Không log nội dung tài liệu,
  prompt, câu hỏi, API key — chi tiết `docs/rag-core/logging.md`.
- Docstring 1 dòng nêu mục đích. Comment giải thích **vì sao**, không kể lại code.
- Lỗi: raise `ValueError`/`IngestError` với thông điệp tiếng Việt, kèm ngữ cảnh (tên file, số
  trang). Không nuốt exception.

## Tài liệu

Docs chi tiết nằm trong `docs/rag-core/`, mỗi module một file. Trong code chỉ giữ docstring ngắn
(2–4 dòng) và comment 1 dòng cho chỗ dễ sai, kèm dòng `Chi tiết: docs/rag-core/<module>.md`.

| Code                                                   | Docs                                              |
| ------------------------------------------------------ | ------------------------------------------------- |
| `rag_core/pdf.py`                                      | `docs/rag-core/pdf.md`                            |
| `rag_core/markdown.py`                                 | `docs/rag-core/markdown.md`                       |
| `rag_core/chunker.py`                                  | `docs/rag-core/chunker.md`                        |
| `rag_core/embedder.py`                                 | `docs/rag-core/embedder.md`                       |
| `rag_core/index.py`, `rag_core/embedcache.py`          | `docs/rag-core/search.md`                         |
| `rag_core/rag.py`, `rag_core/llm.py`                   | `docs/rag-core/answer.md`                         |
| `rag_core/store.py`, `schema.py`, `models.py`          | `docs/rag-core/store.md`                          |
| `rag_core/commands.py`, `rag_core/cli.py`              | `docs/rag-core/index.md` (mục 5)                  |
| `rag_core/main.py`, `schemas.py`, `service.py`, `api/` | `docs/rag-core/api.md`                            |
| `rag_core/ingest.py`                                   | `docs/rag-core/store.md` + `api.md`               |
| `rag_core/eval.py`                                     | `docs/rag-core/eval.md`                           |
| `rag_core/dump.py`                                     | `docs/rag-core/chunker.md` (mục 6)                |
| `rag_core/config.py`, `rag_core/text.py`               | `docs/rag-core/index.md` (bảng cấu hình), doctest |

- Đổi hành vi, tham số hoặc bẫy → cập nhật doc tương ứng **trong cùng commit**.
- Docs không chép lại chữ ký hàm; chỉ nêu khái niệm, quy tắc, bẫy, ví dụ chạy.
- Markdown: một H1 mỗi file, heading tăng dần, code fence ghi ngôn ngữ, bảng có dòng `| --- |`, dòng
  ≤ 100 ký tự (không tính dòng bảng), không trailing space, một dòng trống giữa các block, tên file
  snake_case.

### Format

`npx --yes prettier@3 --write "docs/**/*.md" "AGENTS.md"`

Config ở `.prettierrc.json` (`printWidth: 100`, `proseWrap: always`, `endOfLine: lf`). Lần đầu cần
mạng để tải prettier; sau khi sửa tay docs thì chạy lệnh này trước khi commit.

## Kiểm chứng

- Cài một lần: `uv sync` → có lệnh `rag-core`, `rag-core-api`.
- `uv run pytest -q` pass.
- `uv run basedpyright src/rag-core` → 0 lỗi (type check).
- Smoke API: `rag-core-api` → `GET /health`, `POST /v1/search`, `POST /v1/chat`.
- `uv run python scripts/check_docs.py` pass (quy ước markdown của docs và AGENTS.md).
- `npx --yes prettier@3 --check "docs/**/*.md" "AGENTS.md"` pass.
- Test không tải model, không gọi mạng: embedder giả (fixture trong `conftest.py`).
- Ví dụ `>>>` trong docstring phải chạy đúng (`tests/test_text_doctest.py` gọi `doctest.testmod`).
- Nghiệm thu trên dữ liệu thật: 7 PDF trong `data/raw/pdf`.
- Báo cáo ngắn: việc đã làm + bằng chứng (số chunk, số test, output lệnh).

## Cấu trúc hiện tại

```text
pyproject.toml  uv.lock  .python-version   # uv workspace (member: src/rag-core)
CHANGELOG.md  README.md                    # lịch sử phát hành + hướng dẫn
docs/rag-core/  index.md  pdf.md  markdown.md  chunker.md  embedder.md
src/rag-core/
  pyproject.toml   # package rag-core; scripts rag-core, rag-core-api
  rag_core/        config.py  text.py  pdf.py  markdown.py  chunker.py  embedder.py
                    schema.py  models.py  service.py  api/  ocr/  logging.py
                    reader.py  docx.py  xlsx.py  pptx.py  html.py  md.py
                    csv_reader.py  txt.py  eml.py  errors.py
                    index.py  embedcache.py  store.py  ingest.py  rag.py  llm.py
                    eval.py  dump.py  commands.py  cli.py  schemas.py  main.py
  tests/           test_text.py  test_text_doctest.py  test_markdown.py  test_chunker.py
                    test_dump.py  test_index.py  test_embedcache.py  test_eval.py
                    test_store.py  test_commands.py  test_rag.py  test_llm.py
                    test_api.py  conftest.py
  eval/            questions.json  gold_v2.json  negatives.json  gold_drop.json
                    sources.json
```

Docs: `docs/rag-core/` (13 file: index, pdf, markdown, chunker, embedder, search, store, eval,
answer, api, ocr, logging, formats).

## Phát hành & changelog

- Mọi thay đổi hành vi thêm một bullet vào mục `[Unreleased]` của `CHANGELOG.md`.
- Khi phát hành: đổi tên mục thành `[x.y.z] - YYYY-MM-DD`, cập nhật `version` trong
  `src/rag-core/pyproject.toml`, chạy `uv lock` nếu cần, commit, rồi tag annotated `vX.Y.Z`.
- Changelog tiếng Việt, chỉ ghi việc đã xong; kế hoạch tương lai để trong README.

## Git (khi khởi tạo)

Conventional Commits: `feat:`, `fix:`, `refactor:`, `test:`, `chore:`. Một commit = một thay đổi có
nghĩa, thông điệp ngắn gọn.
