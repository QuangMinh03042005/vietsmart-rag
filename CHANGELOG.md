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

Tóm tắt (bản đầy đủ: `git show v0.2.0:CHANGELOG.md`): OCR Surya, DOCX/XLSX, schema v2, ingest nền,
logging.

### Added

- OCR trang scan (Surya 2.5 GGUF qua llama.cpp, extra `ocr`): `--ocr`, `--force-ocr`, `PageText`
  thêm `source`/`confidence`/`ocr_engine`, lưu ảnh trang, `--clean-pages`.
- Schema v2: bảng `pages`; `documents.kind/ocr_engine/scan_pages`; `chunks.verified/confidence`.
- Ingest nền `POST /v1/documents?background=true` + `GET /v1/jobs/{id}`; `GET .../pages`.
- DOCX/XLSX readers; `scripts/ocr_eval.py`, `setup_llama_cpp.py`; logging xoay vòng, JSON,
  `X-Request-ID`.

### Changed

- Pin `transformers` 5.26.0 → 5.17.0 (Surya 2.5 cần < 5.18).

## [0.1.0] - 2026-12-11

Bản v1 (bản đầy đủ: `git show v0.1.0:CHANGELOG.md`): PDF text → chunk → bge-m3 → hybrid search →
answer có trích dẫn; CLI + FastAPI.

### Added

- Pipeline PDF text (pymupdf4llm → markdown → chunk theo Chương/Điều/Khoản); embedding bge-m3 +
  cache; BM25 (k1=1.5, b=0.75) + cosine + RRF (k=60) tự viết.
- SQLite (`documents`, `chunks`, `chunk_vectors`), cascade, ingest idempotent theo sha256,
  `--force`.
- CLI (`--ingest/--search/--ask/--eval/--show`) + FastAPI (upload/CRUD, search, chat SSE,
  health/stats, API key tuỳ chọn).
- Trả lời có trích dẫn, 2 lớp từ chối, marker `KHÔNG_TÌM_THẤY`; eval 21 câu; docs + `check_docs.py`.

### Changed

- BM25 weight 0.7 → 0.5 sau eval; `Chunk` thêm `document`/`document_id`.

## Quy trình cập nhật

1. Thay đổi hành vi → thêm bullet vào mục `[Unreleased]`.
2. Khi phát hành: đổi `[Unreleased]` thành `[x.y.z] - YYYY-MM-DD`, tăng `version` trong
   `src/rag-core/pyproject.toml`, `uv lock`, commit, rồi tạo tag `vX.Y.Z`.
3. Chỉ ghi việc đã xong; kế hoạch tương lai để trong README. Bản cũ hơn 1 bản được nén còn 3–4
   bullet (bản đầy đủ xem qua `git show vX.Y.Z:CHANGELOG.md`).
