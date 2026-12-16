# Changelog

Mọi thay đổi đáng chú ý của repo ghi ở đây. Định dạng theo
[Keep a Changelog](https://keepachangelog.com/vi/1.1.0/), đánh version theo SemVer. Mỗi bản ghi chia
mục: Added, Changed, Fixed, Removed, Security.

## [0.3.0] - 2026-12-17

### Added

- Reader **PPTX, HTML, Markdown, CSV, TXT, EML** (cùng hợp đồng `PageText`), mở rộng upload API và
  `collect_documents` (quét đệ quy).
- `scripts/fetch_corpus.py` tải Wikipedia + PDF theo `sources.json` (retry/backoff khi gặp 429);
  `scripts/retitle_pdfs.py` đổi tên PDF theo tiêu đề; `eval/sources.json` 53 nguồn PDF Công báo.
- `scripts/make_gold.py` sinh câu hỏi bằng LLM (validate `answer_contains`, lấy mẫu trải đều, bỏ
  preamble "Căn cứ", `--doc`/`--page-min`/`--legal`, resume), `filter_gold.py` (`--drop-file`),
  `annotate_gold.py` (domain/difficulty).
- Eval thêm `answer_contains`, `split`, `domain`, `difficulty`, `category`, metric `citation_hit`,
  `false_abstain`, `abstain_by_category`, `margin`; CLI có `--split`/`--domain`.
- `scripts/tune_abstain.py` (quét ngưỡng + biểu đồ), `scripts/eval_answer.py` (abstain end-to-end,
  resume), `scripts/plot_eval.py` (4 biểu đồ vào `docs/rag-core/figures/`).
- Corpus eval công khai **99 tài liệu / 5.847 chunk** (42 Wikipedia + 57 PDF pháp lý); gold **155
  câu** (122 trả lời được — pháp lý 36 — và 33 câu âm 3 nhóm); `eval/gold_drop.json` ghi 34 câu đã
  duyệt bỏ.
- Baseline: Recall@1 0.877, Recall@5 0.959, Recall@10 0.967, MRR 0.912, citation_hit 0.951; abstain
  dense 0.5: 0.091; end-to-end (dense + LLM tự trả `KHÔNG_TÌM_THẤY`): 0.758, false refusal 3.3%.

### Changed

- `WEAK_MATCH_DENSE` 0.35 → **0.5** (trùng mặc định `answer_min_dense`).
- PDF tải từ `sources.json` dùng tiêu đề văn bản làm tên file → `document.title` đúng tiếng Việt.
- `make_gold` lấy mẫu trải đều trên tài liệu, ưu tiên tài liệu ít câu, bỏ trang đã có câu hỏi.
- `annotate_gold` nhận diện văn bản pháp lý theo tiêu đề mới (Luật, Nghị định, Thông tư…).

### Fixed

- `make_gold` sinh trùng id khi `--resume` và tái dùng id đã bỏ; giờ né id trong `gold_drop.json`.
- Chặn chunk bảng vượt `MAX_TABLE_CHARS` (trước tạo chunk 21k ký tự từ bảng Wikipedia).

## [0.2.0] - 2026-12-11

### Added

- OCR trang scan bằng Surya 2.5 (GGUF qua llama.cpp): `rag_core/ocr/` (engine, factory, `OcrLine`),
  `pdf.read_pdf_pages(ocr=..., force_ocr=...)`, lưu ảnh trang, CLI `--ocr`, `--force-ocr`, extra
  `ocr` (`uv sync --extra ocr`).
- `PageText` mang `source` (text/ocr), `confidence`, `ocr_engine`.
- Schema v2: bảng `pages`, `documents.kind/ocr_engine/scan_pages`, `chunks.verified/confidence`;
  citation/hit trả `verified`, prompt cảnh báo nguồn scan.
- Ingest nền: `POST /v1/documents?background=true` (202) + `GET /v1/jobs/{id}`.
- `GET /v1/documents/{id}/pages`; xoá document xoá ảnh trang; `--clean-pages`; tắt access log trùng
  của uvicorn khi chạy `rag-core-api`.
- `scripts/ocr_eval.py` (CER/WER + report JSON) và `scripts/setup_llama_cpp.py` (tải llama-server).
- Hỗ trợ **DOCX** (python-docx: heading, paragraph, bảng) và **XLSX** (openpyxl: mỗi sheet một
  "trang"); `reader.py` chọn reader theo đuôi; API upload nhận `.pdf/.docx/.xlsx`.
- Logging: `setup_logging` (stderr + file xoay vòng), JSON tuỳ chọn, `X-Request-ID`, log ingest/OCR/
  search/answer/LLM/job; không log nội dung tài liệu, prompt, câu hỏi hay API key.

### Changed

- Hạ pin `transformers` 5.26.0 → **5.17.0** (Surya 2.5 yêu cầu < 5.18); bge-m3 đã smoke lại (vector
  1024d, norm 1.0).

## [0.1.0] - 2026-12-11

Bản v1: tra cứu PDF text tiếng Việt bằng hybrid search và trả lời có trích dẫn.

### Added

- Pipeline PDF text: pymupdf4llm → tách markdown → chunk theo Chương/Điều/Khoản, 1200 ký tự, overlap
  150, giữ `page_from`, `page_to`, `section_path`.
- Embedding bge-m3 (pin torch 2.15.0, transformers 5.26.0, sentence-transformers 6.3.0), batch + L2
  normalize, cache vector theo sha256 nội dung.
- Tìm kiếm hybrid tự viết: BM25 (k1=1.5, b=0.75) + cosine + RRF (k=60), cờ `weak_match`.
- SQLite store: `documents`, `chunks`, `chunk_vectors`; cascade delete, migration theo
  `PRAGMA user_version`; ingest idempotent theo sha256, `--force` thay bản cũ trong một transaction.
- CLI: `--ingest`, `--search`, `--ask [--stream]`, `--eval`, `--show`, `--save-md`, `--save-chunks`;
  console script `rag-core`, `rag-core-api`.
- HTTP API FastAPI: upload/CRUD documents, search, chat SSE, health/stats, API key tuỳ chọn; corpus
  snapshot nguyên tử, chat dùng index sẵn.
- Eval 21 câu (18 trả lời được + 3 ngoài phạm vi) với Recall@k, MRR, abstain; report JSON.
- Trả lời có trích dẫn + hai lớp từ chối (trước và sau LLM), marker `KHÔNG_TÌM_THẤY`, kiểm tra
  `[n]`; chạy thật với Ollama qwen3:4b.
- Docs `docs/rag-core/` (10 file), README, quy ước markdown, `scripts/check_docs.py`.
- uv workspace + `uv.lock`; basedpyright trong dev dependencies.

### Changed

- Hạ trọng số BM25 trong RRF từ 0.7 xuống 0.5 sau eval 21 câu.
- Đóng gói `rag_core`; lệnh chuyển sang `uv run ...`; version đọc từ package metadata.
- `Chunk` thêm `document`, `document_id`; tách `service.py`, `api/`, `schema.py`, `models.py`.

### Fixed

- Console Windows cp1252 → ép UTF-8 cho stdout/stderr của CLI.
- SQLite dùng từ nhiều thread (API) → mỗi thread một connection.
- Race reload corpus (chunks/vectors lệch) → `Corpus` snapshot nguyên tử.
- Vector cũ sau khi đổi embedding model → `/health` báo `degraded` + `stale_documents`.
- Upload lỗi parse để lại file rác; xoá document không xoá PDF; `total` chunk sai khi phân trang.
- Bảng quá dài vượt 8192 token → cắt theo dòng và lặp lại header.
- Số trong ngoặc kiểu năm (`[2016]`) bị coi là citation sai → chỉ xét 1..50.

### Removed

- `requirements.txt` (thay bằng uv).
- `src/rag-core/pipeline.py` (file nháp ban đầu).

## Quy trình cập nhật

1. Thay đổi hành vi → thêm bullet vào mục `[Unreleased]`.
2. Khi phát hành: đổi `[Unreleased]` thành `[x.y.z] - YYYY-MM-DD`, tăng `version` trong
   `src/rag-core/pyproject.toml`, commit, rồi tạo tag `vX.Y.Z`.
3. Chỉ ghi việc đã xong; kế hoạch tương lai để trong README.
