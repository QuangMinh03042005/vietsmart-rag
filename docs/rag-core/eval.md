# eval.py — đánh giá chất lượng retrieval và câu trả lời

## 1. Bộ câu hỏi & metric

- `eval/gold_v3.json` (mặc định): **193 câu** — 145 trả lời được + 48 câu âm; chia sẵn dev 123
  (97+26) / test 70 (48+22), corpus 99 tài liệu. `eval/gold_v2.json` (155 câu) giữ lại để so sánh
  baseline v0.3.
- Hard subset thêm vào v0.4: 23 câu dương trang ≥ 4 (19 viết tay + 4 tự sinh, nhiều câu có
  `section_path` thật) và 15 câu âm "cùng chủ đề" mới.
- `eval/questions.json`: 21 câu smoke cũ. `eval/negatives.json`: 48 câu âm (thời sự 10, cùng chủ đề
  32, tiền đề sai 6). `eval/gold_drop.json`: 35 câu đã duyệt bỏ + lý do.
- Mỗi câu: `id`, `question`, `expect_doc`, `expect_sections` hoặc `expect_pages` (khớp
  `section_path`/khoảng trang; trống thì chỉ cần đúng doc), `answer_contains` (cụm phải nằm trong
  chunk top-k; câu âm = `null`), `answerable`, `split` (`dev/test`), `domain` (theo tài liệu),
  `difficulty` (reason/date/number/fact), `category` (câu âm).

Retrieval: **Recall@k** = câu dương có hit đúng trong top-k / tổng câu dương; **MRR** = trung bình
`1/rank` hit đúng đầu tiên; **citation_hit** = câu có `answer_contains` trong top-k / câu có đáp án;
**abstain** = câu âm bị `weak_match` / tổng câu âm; **false abstain** = câu dương bị `weak_match` /
tổng câu dương. Answer-level (`scripts/eval_answer.py`): **abstain_recall**, **false_refusal**,
**citation_rate** (có citation), **cited_doc_hit** (có ít nhất một `[n]` trỏ chunk relevant),
**answer_contains_rate** (cụm đáp án xuất hiện trong câu trả lời), **judge_correct_rate** (LLM judge
local theo rubric correct/partial/incorrect), **llm_error_rate**, latency p50/p95. Top-k eval = 10;
test là **holdout** — không chỉnh trọng số/ngưỡng trên test.

## 2. Cách chạy retrieval

```powershell
uv run rag-core --eval src/rag-core/eval/gold_v3.json --top-k 10 --show 0
uv run rag-core --eval src/rag-core/eval/gold_v3.json --split test --top-k 10 --show 0
uv run rag-core --eval src/rag-core/eval/gold_v3.json --split dev --domain pdf-phap-ly --show 0
```

Cần `--ingest` trước; báo cáo JSON ở `data/rag-core/eval_report.json`.

## 3. Tạo gold tự động & answer eval

```powershell
uv run python scripts/fetch_corpus.py --limit 46   # Wikipedia + PDF trong eval/sources.json
uv run rag-core --ingest data/raw/corpus
uv run python scripts/make_gold.py --num 100 --out src/rag-core/eval/gold_v3.json
# bổ sung câu khó: --resume --legal --page-min 4 --per-doc 2 --num 195
uv run python scripts/filter_gold.py src/rag-core/eval/gold_v3.json --drop-file src/rag-core/eval/gold_drop.json --force
uv run python scripts/annotate_gold.py src/rag-core/eval/gold_v3.json --force
uv run python scripts/eval_answer.py --gold src/rag-core/eval/gold_v3.json --workers 2 --judge --judge-limit 40
```

- `make_gold.py`: LLM sinh `{question, answer}`, validate answer nguyên văn trong chunk; ghi tăng
  dần từng câu, `--resume` chạy tiếp được; lấy mẫu trải đều, bỏ preamble ("Căn cứ" ≥ 3 lần) và trang
  đã có câu; `--doc`, `--page-min`, `--legal`; id mới né `gold_drop.json`.
- `filter_gold.py`: bỏ câu meta/chứa đáp án/quá ngắn-dài; `annotate_gold.py`: gán `domain`,
  `difficulty`. Câu sinh ra **phải duyệt tay**.
- `eval_answer.py` (logic ở `rag_core/answer_eval.py`): chạy `rag.answer` theo split, lưu
  `data/rag-core/answer_eval.json`, resume theo id; `--workers N` chạy song song (mặc định 1),
  `--judge` + `--judge-limit N` chấm mẫu deterministic; dùng chung `httpx.Client`; timeout LLM không
  retry. `tune_abstain.py --split dev` quét ngưỡng dense/rerank; `plot_eval.py` vẽ biểu đồ.

## 4. Kết quả hiện tại (gold_v3: 193 câu, 99 tài liệu / 5.847 chunk)

| split        | R@1   | R@5   | R@10  | MRR   | citation_hit | abstain |
| ------------ | ----- | ----- | ----- | ----- | ------------ | ------- |
| all (145+48) | 0.848 | 0.959 | 0.972 | 0.894 | 0.959        | 0.125   |
| dev (97+26)  | 0.804 | 0.948 | 0.969 | 0.865 | 0.948        | 0.115   |
| test (48+22) | 0.938 | 0.979 | 0.979 | 0.955 | 0.979        | 0.136   |

- Hard subset (23 dương + 15 âm mới): R@1 0.696, R@5 0.957, R@10 1.000, MRR 0.800, citation_hit
  1.000, abstain dense 0.200.
- Phân bố gold_v3: pháp lý 59, công nghệ 41, y tế 10, giáo dục 10, địa lý 7…; fact 112, number 16,
  reason 11, date 6; phủ 41 tài liệu. Lịch sử số liệu: `CHANGELOG.md`/git.
- `citation_hit` cao vì câu sinh từ chính chunk — không thay thế đánh giá câu trả lời của LLM.

### 4.1 Abstain & reranker

Dense-only trên gold_v3 dev (`tune_abstain.py --split dev`): ngưỡng 0.54 tối ưu theo ràng buộc false
abstain ≤ 5% (abstain 0.385 / false 0.031) nhưng chưa đo lại end-to-end toàn bộ nên giữ mặc định
**0.5**; end-to-end v0.3 trên gold_v2: 0.758, false refusal 3,3% (xem `CHANGELOG.md`). Reranker
spike trên gold_v2 dev: baseline R@1 0.850 / MRR 0.893; mmarco-mMiniLMv2 R@1 0.860, MRR 0.893
(~2,8s/20 cặp CPU); bge-reranker-v2-m3 ~31s/20 cặp nên dừng. Gate không đạt → reranker mặc định tắt;
chi tiết [search.md](search.md) mục 5.

### 4.2 Answer eval & biểu đồ

Smoke 4 câu (2 dương + 2 âm, judge mẫu 2 câu): abstain_recall 1.0, false_refusal 0.0, cited_doc_hit
1.0, answer_contains_rate 1.0, judge_correct_rate 1.0. Benchmark 4 câu không judge: workers 1/2/4 =
**183s / 46s / 50s** trên CPU 16 nhân (khuyến nghị `--workers 2`); judge 2 câu trên kết quả cũ 22s;
`RAGCORE_LLM_MAX_TOKENS=512` chạy 1 câu OK (27,5s, `answer_contains` 1.0). Chưa chạy full gold_v3
(~2 giờ qwen3:4b CPU); chạy đủ ghi `answer_eval.json` và vẽ `answer_metrics.png`. Figures:
`eval_metrics.png`, `eval_rank.png`, `eval_per_doc.png`, `abstain_curve.png`, `ocr_metrics.png`; vẽ
lại: `uv run python scripts/plot_eval.py`.

## 5. Giới hạn & kiểm chứng

- Gold **tự sinh** từ chunk + một phần viết tay; 35 câu đã bỏ có chủ đích, phần còn lại chưa đọc
  từng câu. 48 câu âm chưa phủ hết kiểu câu ngoài phạm vi; 88/145 câu dương vẫn ở trang 1–3, 49/145
  có `section_path` thật.
- Chưa có báo cáo answer-level đầy đủ trên gold_v3 do chi phí chạy LLM local CPU; không dùng bộ này
  để tune hàng loạt tham số.
- Test: `uv run pytest src/rag-core/tests/test_eval.py -q`
