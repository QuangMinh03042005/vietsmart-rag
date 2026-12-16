# eval.py — đánh giá chất lượng retrieval

## 1. Bộ câu hỏi & metric

- `eval/gold_v2.json`: bộ chính — **155 câu** (122 trả lời được + 33 câu âm), corpus 99 tài liệu.
- `eval/questions.json`: 21 câu smoke cũ. `eval/negatives.json`: nguồn 33 câu âm (thời sự 10, cùng
  chủ đề 17, tiền đề sai 6). `eval/gold_drop.json`: 34 câu đã duyệt bỏ + lý do.
- Mỗi câu: `id`, `question`, `expect_doc`, `expect_sections` hoặc `expect_pages` (khớp
  `section_path`/khoảng trang; trống thì chỉ cần đúng doc), `answer_contains` (cụm phải nằm trong
  chunk top-k; câu âm = `null`), `answerable`, `split` (`dev/test`), `domain` (theo tài liệu),
  `difficulty` (reason/date/number/fact), `category` (câu âm).

Metric: **Recall@k** = câu dương có hit đúng trong top-k / tổng câu dương; **MRR** = trung bình
`1/rank` hit đúng đầu tiên; **citation_hit** = câu có `answer_contains` trong top-k / câu có đáp án;
**abstain** = câu âm bị `weak_match` / tổng câu âm; **false abstain** = câu dương bị `weak_match` /
tổng câu dương; **abstain end-to-end** = câu âm bị `rag.answer` từ chối / tổng câu âm. Top-k eval =
10; test là **holdout** — không chỉnh trọng số/ngưỡng trên test.

## 2. Cách chạy

```powershell
uv run rag-core --eval src/rag-core/eval/gold_v2.json --top-k 10 --show 0
uv run rag-core --eval src/rag-core/eval/gold_v2.json --split test --top-k 10 --show 0
uv run rag-core --eval src/rag-core/eval/gold_v2.json --split dev --domain pdf-phap-ly --show 0
```

Cần `--ingest` trước; báo cáo JSON ở `data/rag-core/eval_report.json`.

## 3. Tạo gold tự động

```powershell
uv run python scripts/fetch_corpus.py --limit 46   # Wikipedia + PDF trong eval/sources.json
uv run rag-core --ingest data/raw/corpus
uv run python scripts/make_gold.py --num 100 --out src/rag-core/eval/gold_v2.json
# bổ sung pháp lý: --resume --legal --num 156 (xem --help)
uv run python scripts/filter_gold.py src/rag-core/eval/gold_v2.json --drop-file src/rag-core/eval/gold_drop.json --force
uv run python scripts/annotate_gold.py src/rag-core/eval/gold_v2.json --force
```

- `make_gold.py`: LLM sinh `{question, answer}`, validate answer nguyên văn trong chunk; lấy mẫu
  trải đều, bỏ preamble ("Căn cứ" ≥ 3 lần) và trang đã có câu, ưu tiên tài liệu ít câu; `--doc`,
  `--page-min`, `--legal`, `--resume`; id mới né id trong `gold_drop.json`.
- `filter_gold.py`: bỏ câu meta/chứa đáp án/quá ngắn-dài; `--drop-file` bỏ câu đã duyệt tay.
  `annotate_gold.py`: gán `domain`, `difficulty`. Câu sinh ra **phải duyệt tay**.

## 4. Kết quả hiện tại (gold 155 câu, 99 tài liệu / 5.847 chunk)

| split        | R@1   | R@5   | R@10  | MRR   | citation_hit | abstain |
| ------------ | ----- | ----- | ----- | ----- | ------------ | ------- |
| all (122+33) | 0.877 | 0.959 | 0.967 | 0.912 | 0.951        | 0.091   |
| dev (80+19)  | 0.850 | 0.950 | 0.963 | 0.893 | 0.938        | 0.105   |
| test (42+14) | 0.929 | 0.976 | 0.976 | 0.948 | 0.976        | 0.071   |

- Phân bố: pháp lý 36, công nghệ 41, y tế 10, giáo dục 10, địa lý 7…; fact 90, number 15, reason 11,
  date 6; phủ 37 tài liệu. Lịch sử số liệu: `CHANGELOG.md`/git.
- `citation_hit` cao vì câu sinh từ chính chunk — không thay thế đánh giá câu trả lời của LLM.

### 4.1 Abstain

Dense-only: 0.50 → chặn 0.091 câu âm / 0.008 câu dương; 0.55 → 0.333 / 0.074; 0.60 → 0.545 / 0.213.
Chọn **0.5** (`WEAK_MATCH_DENSE` = mặc định `answer_min_dense`); margin top1−top2 không tách tốt
hơn. End-to-end (`rag.answer`, top_k=5: ngưỡng dense + LLM tự trả `KHÔNG_TÌM_THẤY`): thời sự 9/10,
cùng chủ đề 10/17, tiền đề sai 6/6 → **25/33 = 0.758**.

- **False refusal 4/122 = 3.3%** (`g064` weak_match; `g113`, `g119`, `g164` LLM từ chối);
  citation_rate 1.00; lý do chặn: `llm_empty` 25, `weak_match` 4.
- 10 câu pháp lý dài timeout 60s → chạy lại với `RAGCORE_LLM_TIMEOUT=300` thì trả lời hết.
- 8 câu lọt đều "cùng chủ đề" (GDP, Thủ tướng, sinh viên ĐHQG, nhiệt độ, nước biển 2100, Paris 2015,
  Luật Đất đai) + `u083`; muốn cao hơn phải kiểm tra entailment theo vế câu hỏi.
- Chạy lại: `tune_abstain.py` → `data/rag-core/abstain_tuning.json`; `eval_answer.py` (resume) →
  `data/rag-core/answer_eval.json`.

### 4.2 Biểu đồ

`docs/rag-core/figures/`: `eval_metrics.png` (metric theo split), `eval_rank.png` (hạng chunk đúng),
`eval_per_doc.png` (Recall@1 theo tài liệu), `abstain_curve.png` (quét ngưỡng), `ocr_metrics.png`
(CER/WER synthetic). Vẽ lại: `uv run python scripts/plot_eval.py`.

## 5. Giới hạn & kiểm chứng

- Gold **tự sinh** từ chunk; 34 câu đã bỏ có chủ đích nhưng phần còn lại chưa đọc từng câu.
- 33 câu âm (14 ở test) chưa phủ hết kiểu câu ngoài phạm vi.
- Câu hỏi vẫn tập trung ở trang 1–3 (88/122 câu); chỉ 26/122 câu có `section_path` thật.
- Không dùng bộ này để **tune hàng loạt** tham số;
  `uv run pytest src/rag-core/tests/test_eval.py -q`
