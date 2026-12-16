# eval.py - đánh giá chất lượng retrieval và câu trả lời

## 1. Bộ câu hỏi & metric

- `eval/gold_v3.json` (mặc định): **193 câu** - 145 trả lời được + 48 câu âm; dev 123 (97+26) / test
  70 (48+22), corpus 99 tài liệu. `eval/gold_v2.json` (155 câu) giữ để so sánh baseline.
- Hard subset: 23 câu dương trang ≥ 4 (19 viết tay + 4 tự sinh, nhiều câu có `section_path` thật,
  `g175`–`g193` + `g195`–`g198`) và 15 câu âm "cùng chủ đề" mới (`u108`–`u122`).
- `eval/questions.json`: 21 câu smoke cũ. `eval/negatives.json`: 48 câu âm (thời sự 10, cùng chủ đề
  32, tiền đề sai 6). `eval/gold_drop.json`: 35 câu đã duyệt bỏ + lý do.
- Mỗi câu: `id`, `question`, `expect_doc`, `expect_sections`/`expect_pages` (khớp
  `section_path`/khoảng trang; trống thì chỉ cần đúng doc), `answer_contains` (cụm trong chunk
  top-k; câu âm = `null`), `answerable`, `split`, `domain`, `difficulty`, `category` (câu âm).

Retrieval: **Recall@k** = câu dương có hit đúng trong top-k / tổng câu dương; **MRR** = trung bình
`1/rank` hit đúng đầu tiên; **citation_hit** = câu có `answer_contains` trong top-k / câu có đáp án;
**abstain** = câu âm bị `weak_match` / tổng câu âm; **false abstain** = câu dương bị `weak_match` /
tổng câu dương. Answer-level (`scripts/eval_answer.py`): **abstain_recall**, **false_refusal**,
**citation_rate** (có citation), **cited_doc_hit** (có ít nhất một `[n]` trỏ chunk relevant),
**answer_contains_rate** (cụm đáp án xuất hiện trong câu trả lời), **judge_correct_rate** (LLM judge
local theo rubric correct/partial/incorrect), **llm_error_rate**, latency p50/p95. Top-k eval = 10;
test là **holdout** - không chỉnh trọng số/ngưỡng trên test.

## 2. Cách chạy retrieval

```powershell
uv run rag-core --eval src/rag-core/eval/gold_v3.json --top-k 10 --show 0
```

Cần `--ingest` trước; báo cáo JSON ở `data/rag-core/eval_report.json`.

## 3. Tạo gold tự động & answer eval

```powershell
uv run python scripts/fetch_corpus.py --limit 46   # Wikipedia + PDF trong eval/sources.json
uv run rag-core --ingest data/raw/corpus
uv run python scripts/make_gold.py --num 100 --out src/rag-core/eval/gold_v3.json
uv run python scripts/filter_gold.py src/rag-core/eval/gold_v3.json --drop-file src/rag-core/eval/gold_drop.json --force
uv run python scripts/annotate_gold.py src/rag-core/eval/gold_v3.json --force
uv run python scripts/eval_answer.py --gold src/rag-core/eval/gold_v3.json --workers 2 --judge --judge-limit 40
```

- `make_gold.py`: LLM sinh `{question, answer}` (validate nguyên văn trong chunk), ghi tăng dần từng
  câu, `--resume`; lấy mẫu trải đều, bỏ preamble và trang đã có câu; `--doc/--page-min/--legal`.
- `filter_gold.py`: bỏ câu meta/chứa đáp án/quá ngắn-dài; `annotate_gold.py`: gán `domain`,
  `difficulty`. Câu sinh ra **phải duyệt tay**.
- `eval_answer.py` (logic ở `rag_core/answer_eval.py`): chạy `rag.answer` theo split, lưu
  `answer_eval.json`, resume theo id; `--workers N` song song, `--judge` + `--judge-limit N` chấm
  mẫu deterministic; timeout LLM không retry. `tune_abstain.py` quét ngưỡng; `plot_eval.py` vẽ biểu
  đồ.

## 4. Kết quả hiện tại (gold_v3: 193 câu, 99 tài liệu / 5.847 chunk)

| split        | R@1   | R@5   | R@10  | MRR   | citation_hit | abstain |
| ------------ | ----- | ----- | ----- | ----- | ------------ | ------- |
| all (145+48) | 0.848 | 0.959 | 0.972 | 0.894 | 0.959        | 0.125   |
| dev (97+26)  | 0.804 | 0.948 | 0.969 | 0.865 | 0.948        | 0.115   |
| test (48+22) | 0.938 | 0.979 | 0.979 | 0.955 | 0.979        | 0.136   |

- Hard subset retrieval (23 dương + 15 âm): R@1 0.696, R@5 0.957, R@10 1.000, MRR 0.800,
  citation_hit 1.000, abstain dense 0.200.
- Phân bố gold_v3: pháp lý 59, công nghệ 41, y tế 10, giáo dục 10, địa lý 7; fact 112, number 16,
  reason 11, date 6; phủ 41 tài liệu. Lịch sử số liệu: `CHANGELOG.md`/git.
- `citation_hit` cao vì câu sinh từ chính chunk - không thay thế đánh giá câu trả lời của LLM.

### 4.1 Abstain & reranker

Dense-only trên gold_v3 dev (`tune_abstain.py --split dev`): ngưỡng 0.54 tối ưu theo ràng buộc false
abstain ≤ 5% (abstain 0.385 / false 0.031) nhưng chưa đo lại end-to-end nên giữ mặc định **0.5**.
Reranker mặc định tắt; chi tiết spike và gate [search.md](search.md) mục 5.

### 4.2 Answer eval & biểu đồ

Full gold_v3 (`qwen3:4b-instruct-2507-q4_K_M` CPU, top_k 5, timeout 300s, `--workers 2`,
`--judge-limit 40`, reranker tắt; 193 câu + 40 judge ~112 phút):

| split        | abstain_recall | false_refusal | cited_doc_hit | answer_contains | judge_correct |
| ------------ | -------------- | ------------- | ------------- | --------------- | ------------- |
| all (145+48) | 0.813          | 0.041         | 0.784         | 0.621           | 0.750 (40)    |
| dev (97+26)  | 0.808          | 0.041         | 0.763         | 0.608           | 0.704 (27)    |
| test (48+22) | 0.818          | 0.042         | 0.826         | 0.646           | 0.846 (13)    |

- `answer_eval.json`: `llm_error_rate` 0.0, p50 65.5s / p95 91.2s / max 123.6s (vượt timeout cũ
  120s), `citation_rate` 1.0; hard subset: abstain 0.933, false refusal 0.043, cited_doc_hit 0.864.
- Lỗi chính: 6 false refusal (5 `llm_empty`, 1 `weak_match`); 9/48 câu âm lọt (8 `cung-chu-de`, 1
  `thoi-su`; 14/15 âm hard mới bị chặn); 30/139 câu trả lời sai `cited_doc_hit` (17 `bad_citation`
  dùng `[n]` > top_k, 11 trích nhầm rank, 2 không trích).
- Judge chỉ chấm mẫu 40 câu deterministic, dùng `answer_contains` làm đáp án chuẩn nên phạt cả câu
  trả lời thêm ý ngoài cụm; `judge_correct` chỉ tham khảo, không phải benchmark.

Figures: `eval_metrics.png`, `eval_rank.png`, `eval_per_doc.png`, `abstain_curve.png`,
`ocr_metrics.png`, `answer_metrics.png`; vẽ lại: `uv run python scripts/plot_eval.py`.

## 5. Giới hạn & kiểm chứng

- Gold **tự sinh** + viết tay một phần; 35 câu bỏ có chủ đích, phần còn lại chưa đọc từng câu; 48
  câu âm chưa phủ hết kiểu ngoài phạm vi; 88/145 câu dương ở trang 1-3, 49/145 có `section_path`.
- Full answer eval đã chạy với timeout 300s, retries 0, judge mẫu 40; chưa audit tay toàn bộ 30 câu
  citation sai/6 false refusal/9 câu âm lọt. Không dùng bộ này để tune hàng loạt tham số.
- Test: `uv run pytest src/rag-core/tests/test_eval.py -q`
