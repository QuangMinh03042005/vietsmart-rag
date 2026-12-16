# AGENTS.md — vietsmart-rag

Hệ thống tra cứu tài liệu tiếng Việt, microservice `src/rag-core`.

## Phạm vi & ràng buộc

- Định dạng: PDF text + OCR tuỳ chọn, DOCX, XLSX, PPTX, HTML, MD, CSV, TXT, EML. Thêm format → cập
  nhật `docs/rag-core/formats.md` + `reader.py`.
- **Cấm framework RAG** (LangChain, LlamaIndex…); tự viết chunking, BM25, cosine, RRF, prompt.
- Thư viện: pymupdf4llm, sentence-transformers, fastapi/uvicorn, httpx, pytest, ruff, numpy,
  python-docx, openpyxl, python-pptx, lxml, matplotlib (dev), llama-cpp (extra `ocr`). Thêm
  dependency → hỏi trước.
- Dùng **uv** (workspace root, member `src/rag-core`), commit `uv.lock`; không pip/requirements. Pin
  `torch==2.15.0`, `transformers==5.17.0` (Surya 2.5 cần < 5.18), `sentence-transformers==6.3.0`.

## Quy ước

- Đặt tên: module snake_case (`chunker.py`), hàm động từ + đối tượng (`chunk_pages`), private `_` +
  động từ (`_split_at_khoan`), class PascalCase (`SearchHit`), hằng UPPER_SNAKE (`MAX_CHUNK_CHARS`),
  env `RAGCORE_*`, test `test_<hành_vi>_<điều_kiện>`. Định danh tiếng Anh; comment/docstring/lỗi
  tiếng Việt; viết tắt chỉ khi là thuật ngữ (`bm25`, `rrf`, `top_k`…).
- Type hint đủ tham số/trả về (kể cả `-> None`), Python 3.12 (`list[Chunk]`, `str | None`), cấm
  `List/Optional/Dict/Union`. Miền: `@dataclass(frozen=True, slots=True)`; HTTP: pydantic; `Any` chỉ
  ở biên parse có comment; trả nhiều giá trị → dataclass; không mutate tham số;
  `text.py`/`chunker.py` thuần. `ruff format` + `ruff check --fix` sạch; hàm ≤ 50 dòng, file ≤ 300
  dòng, lồng ≤ 3 cấp.
- Không global mutable; singleton lười `get_embedder()`, `get_settings()`. Log bằng `logging`, chỉ
  `cli.py` + `scripts/` được `print`; không log nội dung tài liệu, prompt, câu hỏi, API key
  (`logging.md`). Docstring 1 dòng; comment giải thích **vì sao**; lỗi `ValueError`/`IngestError`
  tiếng Việt có ngữ cảnh, không nuốt exception.

## Tài liệu

Docs ở `docs/rag-core/`, mỗi module một file; code giữ docstring ngắn + comment chỗ dễ sai + dòng
`Chi tiết: docs/rag-core/<module>.md`.

- `pdf/markdown/chunker/dump` → `pdf.md`, `markdown.md`, `chunker.md`; `reader` +
  `html/md/csv_reader/txt/eml/docx/xlsx/pptx` → `formats.md`; `ocr/` → `ocr.md`.
- `embedder/index/embedcache/reranker` → `embedder.md`, `search.md`; `store/schema/models/ingest` →
  `store.md` (+ upload `api.md`).
- `rag/llm` → `answer.md`; `main/schemas/service/api/` → `api.md`;
  `logging/eval/answer_eval/scripts/eval` → `logging.md`, `eval.md`; `config/text/commands/cli` →
  `index.md`.

Quy tắc docs: **1 sự thật nằm ở 1 file** (chỗ khác link), không chép chữ ký hàm; không để số đo lịch
sử (lịch sử ở `CHANGELOG.md`/git); mỗi file ≤ 100 dòng; bảng/bullet thay văn xuôi; ≤ 1 ví dụ mỗi
lệnh; đổi hành vi/tham số/bẫy → cập nhật doc trong cùng commit.

Format: `npx --yes prettier@3 --write "docs/**/*.md" "AGENTS.md" "README.md" "CHANGELOG.md"`
(`.prettierrc.json`: printWidth 100, proseWrap always, endOfLine lf).

## Kiểm chứng

`uv sync` cho lệnh `rag-core`, `rag-core-api`. Trước khi xong:

- `uv run ruff format src/rag-core scripts && uv run ruff check --fix src/rag-core scripts`
- `uv run pytest -q` (không mạng/model; embedder giả trong `conftest.py`)
- `uv run basedpyright src/rag-core` (0 lỗi)
- `uv run python scripts/check_docs.py`
- `npx --yes prettier@3 --check "docs/**/*.md" "AGENTS.md" "README.md" "CHANGELOG.md"`
- Đổi API/CLI: smoke `rag-core-api` → `GET /health`, `POST /v1/search`, `POST /v1/chat`.
- Ví dụ `>>>` trong docstring chạy đúng (`test_text_doctest.py`); nghiệm thu data thật bằng
  `data/raw/corpus` + `eval/gold_v2.json`.

Báo cáo ngắn: việc đã làm + bằng chứng (số chunk, số test, output lệnh).

## Phát hành & git

- Mọi thay đổi hành vi thêm bullet `[Unreleased]` trong `CHANGELOG.md` (tiếng Việt, chỉ việc đã
  xong; kế hoạch ở README).
- Phát hành: `[Unreleased]` → `[x.y.z] - YYYY-MM-DD`, nâng `version` trong
  `src/rag-core/pyproject.toml`, `uv lock`, commit, tag annotated `vX.Y.Z`.
- **Bản cũ rút gọn**: bản mới phát hành thì nén mục cũ hơn 1 bản về 3–4 bullet (đầy đủ:
  `git show vX.Y.Z:CHANGELOG.md`).
- Conventional Commits: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`; một commit = một
  thay đổi có nghĩa.
