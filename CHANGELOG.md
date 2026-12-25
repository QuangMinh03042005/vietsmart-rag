# Changelog

Mọi thay đổi đáng chú ý của repo ghi ở đây. Định dạng theo
[Keep a Changelog](https://keepachangelog.com/vi/1.1.0/), đánh version theo SemVer. Mỗi bản ghi chia
mục: Added, Changed, Fixed, Removed, Security.

## [Unreleased]

### Added

- Hội thoại nhiều lượt (`answer/history.py`: `history` tối đa 6 lượt + `rewrite_query` fail-open chỉ
  chạy khi có lịch sử) và lọc theo tài liệu (`document_ids`) đồng bộ trên `ChunkIndex`,
  `rag.answer`/`answer_stream`, FastAPI (`/v1/search`, `/v1/chat`) và Web UI (checkbox tài liệu, nút
  "Hội thoại mới", dòng `rewritten_question`).
- Tích hợp `vietsmart-chunk-tagger` (HTTP microservice, 0 dependency mới): SQLite schema v3 thêm
  `chunks.tags_json`, `search/tagger.py` (`HttpTaggerClient` fail-open khi ingest),
  `rag-core --retag` backfill tại chỗ, lọc nhãn `tags`/`tag_mode=any|all` trong search/chat/CLI,
  `GET /v1/tags`, `POST /v1/tags/retag`, thanh chip 14 nhãn + badge trên Web UI và
  `--profile tagger` trong Docker.
- Web UI tra cứu & hỏi đáp phục vụ trực tiếp từ FastAPI tại `GET /` (`rag_core/api/ui.py` +
  `static/{index.html,styles.css,app.js}`): chat streaming SSE bấm xem nguồn `[n]`, tìm kiếm hybrid
  hiển thị điểm từng nhánh, upload nền có poll job, xem chunks, hỗ trợ `X-API-Key` và Dark/Light.
- Đóng gói Docker CPU-only (`Dockerfile` multi-stage non-root, `.dockerignore`, `docker-compose.yml`
  nối Ollama host kèm `--profile ollama`, `docs/rag-core/docker.md`); cấu hình index `pytorch-cpu`
  cho Linux trong `pyproject.toml`/`uv.lock` để bỏ ~4 GB gói CUDA.

### Fixed

- `CitationOut` bổ sung trường `verified: bool = True` để `POST /v1/chat` (`stream=false`) giữ
  nguyên cờ độ tin cậy trang scan như SSE stream.
- Đồng bộ bảng số liệu và biểu đồ retrieval trong `docs/rag-core/eval.md` theo corpus sạch 94 tài
  liệu / 5.234 chunk.

## [0.5.0] - 2026-12-18

### Added

- `RAGCORE_LLM_MAX_TOKENS` (rỗng = không giới hạn) chặn câu trả lời sinh quá dài.
- `eval_answer.py`: `--workers N`, `--judge-limit N`, tách logic sang
  `rag_core/eval/answer_eval.py`.
- `LICENSE` MIT; CI `.github/workflows/ci.yml`: ruff, basedpyright, pytest, docs, prettier.
- README có badge CI/MIT, sơ đồ Mermaid và ảnh demo CLI `demo_cli.png`.

### Changed

- Tái cấu trúc `rag_core` thành 9 subpackage theo miền (`readers`, `ocr`, `chunking`, `storage`,
  `search`, `answer`, `eval`, `api`, `cli`), tách `PageText` sang `readers/base.py` và đưa thư mục
  dữ liệu `eval/` ra gốc repo.
- `llm.py` không retry timeout (tránh 3× timeout = 360s); vẫn retry 408/429/5xx và lỗi mạng.
- Chạy full answer eval gold_v3 (timeout 300s, workers 2, judge mẫu 40; ~112 phút): abstain_recall
  0.813, false_refusal 4,1%, cited_doc_hit 0.784, answer_contains 0.621, judge_correct 0.75, 0 lỗi
  LLM; p50 65,5s / p95 91,2s. Benchmark 4 câu: workers 1/2/4 = 183s / 46s / 50s.

### Fixed

- `readers/html.py` bỏ thẻ footnote (`sup.reference`, `sup.noprint`) và danh mục tham khảo
  (`ol.references`) tránh trùng định dạng trích dẫn `[n]` (không bump `PIPELINE_VERSION`; DB cũ cần
  `--ingest --force` các file HTML). Sau khi nạp lại HTML (5.234 chunk, dấu `[n]` 3.092 → 3):
  retrieval `gold_v3` R@1 0.848 → 0.86, MRR 0.894 → 0.902, citation_hit 0.959 → 0.97; answer eval 86
  câu HTML giảm `bad_citation` 21 → 0, `no_citation` 2 → 0, `cited_doc_hit` 0.726 → 0.940.

## [0.4.0] - 2026-12-16

### Added

- `scripts/eval_answer.py`: eval end-to-end (answer/citation/latency, resume, `--split`, `--judge`);
  thêm `cited_doc_hit`, `answer_contains_rate`, `judge_correct_rate`, `llm_error_rate`, p50/p95.
- `eval/gold_v3.json`: **193 câu** (145 dương + 48 âm; dev 123/test 70), thêm 23 câu dương khó
  (trang ≥ 4, 19 viết tay + 4 tự sinh) và 15 câu âm "cùng chủ đề" mới; `gold_v2.json` giữ lại.
- `rag_core/reranker.py`: CrossEncoder tuỳ chọn (`RAGCORE_RERANK_MODEL`, `RAGCORE_RERANK_TOP_N`,
  `RAGCORE_ANSWER_MIN_RERANK`), mặc định tắt (dev R@1 0.860 vs 0.850, ~2,8s/20 cặp).
- `llm.py`: retry/backoff cho 408/429/5xx/lỗi mạng theo `RAGCORE_LLM_MAX_RETRIES` (mặc định 2);
  stream chỉ retry trước khi phát delta; `answer_stream` phát event `error` khi LLM lỗi.
- `rag.cited_indices()`; `plot_eval.py` vẽ thêm `answer_metrics.png` khi có answer eval mới.

### Changed

- `RAGCORE_LLM_TIMEOUT` mặc định 60 → **120s** (câu pháp lý dài vẫn đặt 300s); thêm cấu hình
  `RAGCORE_LLM_MAX_RETRIES`, `RAGCORE_RERANK_*`, `RAGCORE_ANSWER_MIN_RERANK`.
- `eval.py` thêm `recall_at_10` vào report, `top_rerank`; khi reranker bật, dense của tập ứng viên
  lớn nhất được dùng cho cờ `weak_match`.
- `tune_abstain.py`: `--split`, quét ngưỡng rerank; script eval mặc định dùng `gold_v3.json`.
- `make_gold.py` ghi tăng dần (resume an toàn); sửa `_evenly` khi `--per-doc 1`.

### Fixed

- `make_gold.py` không còn chia 0 với `--per-doc 1`; `gold_drop.json` thêm lý do bỏ câu `g174`.
- Kết quả retrieval cập nhật trên gold_v3: all R@1 0.848 / R@5 0.959 / MRR 0.894 / citation_hit
  0.959; hard subset R@1 0.696 / R@10 1.000; dense abstain 0.125.

## [0.3.0] - 2026-12-17

Tóm tắt (bản đầy đủ: `git show v0.3.0:CHANGELOG.md`): corpus 99 tài liệu, gold 155 câu, eval
retrieval + abstain, reader mở rộng, biểu đồ.

- Reader **PPTX, HTML, Markdown, CSV, TXT, EML**; corpus 99 tài liệu / 5.847 chunk (42 Wikipedia +
  57 PDF); gold 155 câu + negatives + `gold_drop.json`.
- Script sinh/eval: `fetch_corpus.py`, `make_gold.py`, `filter_gold.py`, `annotate_gold.py`,
  `tune_abstain.py`, `eval_answer.py`, `plot_eval.py`.
- Eval thêm `answer_contains`, `split`, `domain`, `difficulty`, `citation_hit`, `false_abstain`;
  `WEAK_MATCH_DENSE` 0.35 → 0.5.
- Biểu đồ trong `docs/rag-core/figures/`; sửa trùng id khi resume gold và chặn bảng > 6000 ký tự.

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
