# eval.py — đánh giá chất lượng retrieval

## 1. Vì sao cần

Search chạy được không có nghĩa là tìm đúng. Eval trả lời: với câu hỏi đã biết đáp án nằm ở đâu, hệ
thống có đưa đúng chunk vào top k không, và có biết "không có thông tin" không.

## 2. Bộ câu hỏi

File `src/rag-core/eval/questions.json`, mỗi câu:

```json
{
  "id": "q01",
  "question": "Thời hạn bảo vệ bí mật nhà nước là bao lâu?",
  "expect_doc": "6656-QĐ-UBND ngày 08.10.2026 (Quy chế)",
  "expect_sections": ["Điều 16"],
  "answerable": true
}
```

| Nhóm             | Câu     | Đặc điểm                                                   |
| ---------------- | ------- | ---------------------------------------------------------- |
| Dễ (bám tiêu đề) | q01–q12 | 7 câu về 1 Điều của Quy chế, 5 câu về 5 quyết định 2 trang |
| Khó (paraphrase) | q16–q21 | hỏi cùng nội dung nhưng **không dùng lại từ khoá tiêu đề** |
| Ngoài phạm vi    | q13–q15 | nồng độ cồn, học phí, hộ chiếu — không có trong 7 PDF      |

- `answer_contains`: cụm đáp án phải nằm trong chunk top-k → đo **citation_hit**.
- `split` (`dev|test`), `domain`, `difficulty`: dùng để lọc báo cáo.
- `expect_sections`: hit đúng khi `section_path` chứa chuỗi này (ưu tiên dùng).
- `expect_pages`: dùng khi tài liệu không có Chương/Điều.
- Không khai báo cả hai → chỉ cần đúng `expect_doc` (mọi chunk của văn bản 2 trang).

## 3. Metric

| Metric        | Công thức                                            | Ý nghĩa                 |
| ------------- | ---------------------------------------------------- | ----------------------- |
| Recall@k      | số câu có hit đúng trong top k / số câu trả lời được | tìm ra được chưa        |
| MRR           | trung bình `1/rank` của hit đúng đầu tiên            | đúng ở hạng mấy         |
| abstain       | tỉ lệ câu ngoài phạm vi có `weak_match`              | có biết mình không biết |
| false abstain | tỉ lệ câu trả lời được bị `weak_match`               | chặn nhầm câu dương     |
| citation_hit  | tỉ lệ câu có `answer_contains` trong top-k           | trích dẫn đúng nội dung |

Top-k mặc định khi eval là 10.

## 4. Cách chạy

```powershell
uv run rag-core --eval src/rag-core/eval/questions.json --top-k 10 --show 0

# so sánh nhánh: dense-only / bm25-only / trọng số khác
uv run rag-core --eval src/rag-core/eval/questions.json --show 0 --dense-weight 1 --bm25-weight 0
uv run rag-core --eval src/rag-core/eval/questions.json --show 0 --dense-weight 0 --bm25-weight 1
rag-core --eval src/rag-core/eval/gold_v2.json --split test --top-k 10
```

Chạy `rag-core --ingest` trước: eval đọc corpus từ `data/rag-core/rag.db`. Kết quả từng câu in ra
bảng; báo cáo JSON ghi ở `data/rag-core/eval_report.json`.

## 4.1 Tạo gold tự động

```powershell
# tải corpus công khai (Wikipedia + manifest URL)
uv run python scripts/fetch_corpus.py --limit 100
uv run rag-core --ingest data/raw/corpus
# sinh câu hỏi bằng LLM local (cần Ollama), có validate answer nằm trong chunk
uv run python scripts/make_gold.py --num 100 --out src/rag-core/eval/gold_v2.json
# sinh bổ sung cho tài liệu/trang chưa test
uv run python scripts/make_gold.py --resume --doc "Quy chế" --page-min 4 --out src/rag-core/eval/gold_v2.json
uv run python scripts/filter_gold.py src/rag-core/eval/gold_v2.json --force
# bỏ câu đã duyệt tay, lý do ghi trong gold_drop.json
uv run python scripts/filter_gold.py src/rag-core/eval/gold_v2.json   --drop-file src/rag-core/eval/gold_drop.json --force
uv run python scripts/annotate_gold.py src/rag-core/eval/gold_v2.json --force
```

- Câu sinh ra ở trạng thái tự động; phải review tay trước khi coi là gold chuẩn.
- `answer_contains` được kiểm tra tự động (phải xuất hiện nguyên văn trong chunk).
- 10 câu ngoài phạm vi được thêm cố định.
- `filter_gold.py` loại câu meta ("bài viết này", "liên kết ngoài"...), câu chứa đáp án trong chính
  câu hỏi, và câu đã duyệt bỏ tay qua `--drop-file`.
- `--doc` + `--page-min` sinh câu cho tài liệu/trang chưa được test.
- `annotate_gold.py` gán `domain` (theo tài liệu nguồn) và `difficulty` (reason/date/number/fact).

## 5. Kết quả gold_v2 (93 câu: 83 trả lời được + 10 ngoài phạm vi)

Corpus: 21 tài liệu (14 Wikipedia + 7 PDF pháp lý), **1.039 chunk**.

### 5.1 Dọn gold

- Bỏ **22 câu**: 16 câu sai/tautology/đáp án rác và 6 câu trùng lặp (3 cặp dev↔test, 2 cặp dev/dev,
  1 cặp test/test). Lý do từng câu: `src/rag-core/eval/gold_drop.json`.
- Ví dụ: "Perceptron giải quyết bài toán nào?" (đáp án XOR — thực tế **không** giải được); "Nghị
  định nào quy định chi tiết việc kiểm tra, rà soát?" (NĐ 187/2025 sửa đổi NĐ 78/2025).
- Trước khi dọn, `domain`/`difficulty` toàn bộ là `auto`; nay gán theo tài liệu và mẫu câu.
- Bổ sung 4 câu cho trang 4–27 của Quy chế 27 trang (trước chỉ có câu ở trang 1–3).

| split     | Recall@1 | Recall@5 | Recall@10 | MRR   | citation_hit | abstain |
| --------- | -------- | -------- | --------- | ----- | ------------ | ------- |
| all (93)  | 0.916    | 0.976    | 0.988     | 0.942 | 0.976        | 0.000   |
| dev (59)  | 0.904    | 0.981    | 0.981     | 0.938 | 0.962        | 0.000   |
| test (34) | 0.935    | 0.968    | 1.000     | 0.951 | 1.000        | 0.000   |

- `citation_hit`: tỉ lệ câu có `answer_contains` nằm trong chunk top-k — cao vì câu sinh từ chính
  chunk; không thay thế đánh giá answer của LLM.
- **abstain = 0** trên 10 câu ngoài phạm vi: top dense vẫn ≥ 0.5. Test chỉ có 3 câu âm nên chưa chốt
  được ngưỡng; cần ngưỡng riêng hoặc classifier cho bước answer.
- Corpus đa miền (công nghệ, pháp luật, y tế, giáo dục…) nên khó hơn bộ 98 chunk trước đó.
- Dọn gold gần như không đổi metric (Recall@1 0.921 → 0.916): câu bị bỏ sai về nội dung, không phải
  nhóm kéo metric.
- Test là holdout: không dùng để chỉnh trọng số.

### 5.4 Ngưỡng abstain

Gold có **33 câu ngoài phạm vi** chia 3 nhóm: thời sự (10), cùng chủ đề nhưng không có trong tài
liệu (17), tiền đề sai (6). Quét ngưỡng dense-only trên 116 câu:

| top_dense | abstain recall | false abstain | precision | F1    |
| --------- | -------------- | ------------- | --------- | ----- |
| 0.50      | 0.303          | 0.012         | 0.909     | 0.455 |
| 0.55      | 0.606          | 0.072         | 0.769     | 0.678 |
| 0.60      | 0.697          | 0.169         | 0.622     | 0.657 |
| 0.65      | 0.848          | 0.398         | 0.459     | 0.596 |

![Quét ngưỡng abstain](figures/abstain_curve.png)

- Không ngưỡng nào đạt "recall cao, chặn nhầm thấp": câu âm cùng chủ đề có dense 0.65–0.77 và
  coverage từ khoá ~1.0, trùng với câu dương.
- Chọn **0.5** (`WEAK_MATCH_DENSE`): chặn ~30% câu âm, **0%** câu dương. Phần còn lại do lớp LLM tự
  từ chối (`KHÔNG_TÌM_THẤY`) xử lý.
- Margin top1−top2 không tách tốt hơn (F1 tốt nhất 0.696 nhưng false abstain 0.145).
- Quét lại: `uv run python scripts/tune_abstain.py`.

### 5.5 Abstain end-to-end (33 âm + 83 dương)

Chạy đúng đường trả lời thật (`rag.answer`, top_k=5): ngưỡng dense + LLM tự từ chối.

| nhóm câu âm | bị chặn | tổng   | tỉ lệ     |
| ----------- | ------- | ------ | --------- |
| thời sự     | 10      | 10     | 1.00      |
| cùng chủ đề | 12      | 17     | 0.71      |
| tiền đề sai | 6       | 6      | 1.00      |
| **tổng**    | **28**  | **33** | **0.848** |

- **False refusal 3/83 = 3.6%**; citation_rate 1.00 trên 80 câu được trả lời.
- Lý do chặn: `llm_empty` 20 (LLM trả `KHÔNG_TÌM_THẤY`), `weak_match` 11 (dense < 0.5).
- 5 câu lọt đều thuộc "cùng chủ đề": sinh viên ĐHQG, xếp hạng THE, nhiệt độ tháng 7, nước biển dự
  báo 2100, Hiệp định Paris 2015 — bài có chủ đề gần nhưng thiếu đúng con số được hỏi.
- 3 câu dương bị chặn nhầm: `g034`, `g113` (LLM từ chối), `g064` (dense 0.45 < 0.5).
- Kết luận: ngưỡng dense một mình chỉ đạt 0.30; lớp LLM nâng lên **0.85** với 3.6% chặn nhầm. Muốn
  cao hơn phải kiểm chứng entailment theo từng vế câu hỏi, không phải chỉnh ngưỡng.
- Chạy: `uv run python scripts/eval_answer.py` (resume, ghi từng câu); chi tiết
  `data/rag-core/answer_eval.json`.

### 5.2 Biểu đồ

![Metrics theo split](figures/eval_metrics.png)

- Recall@1/5/10, MRR, citation_hit, abstain theo all/dev/test.

![Phân bố hạng](figures/eval_rank.png)

- Hạng của chunk đúng đầu tiên; cột "miss" = không có trong top-10.

![Recall@1 theo tài liệu](figures/eval_per_doc.png)

- Tài liệu yếu top-1; dùng để chọn tài liệu cần bổ sung chunk/eval.

![OCR CER/WER](figures/ocr_metrics.png)

- Từ `scripts/ocr_eval.py` (synthetic); không đại diện scan thật.

Vẽ lại: `uv run python scripts/plot_eval.py`.

### 5.3 Bộ 21 câu smoke (lịch sử, 98 chunk)

Bộ cũ vẫn giữ để so sánh cách chọn trọng số; **không** dùng để kết luận chất lượng hiện tại.

```text
biến thể            Recall@1  Recall@5  MRR    abstain
dense only          1.00      1.00      1.000  0.00
bm25 only           0.83      1.00      0.889  0.67
hybrid 1.0 / 0.7    0.94      1.00      0.972  0.00
hybrid 1.0 / 0.5    1.00      1.00      1.000  0.00
```

- Quyết định: `BM25_WEIGHT = 0.5` (0.7 làm 1 câu tụt hạng).
- `bm25 only` có abstain 0.67 chỉ vì hits rỗng, không phải cơ chế abstain thật.

## 6. Giới hạn (đọc trước khi trích số)

- Gold **tự sinh** từ chunk; 22 câu đã duyệt bỏ nhưng phần còn lại chưa đọc từng câu.
- 10 câu ngoài phạm vi (3 ở test) không đủ để chốt ngưỡng `weak_match`.
- Câu hỏi tập trung ở trang 1–3; trang 4+ của Wikipedia chưa có câu.
- Chỉ 10/83 câu có `section_path` thật; phần lớn chỉ kiểm tra đúng tài liệu/trang.
- Không dùng bộ này để **tune hàng loạt** tham số.

## 7. Kiểm chứng

```powershell
uv run pytest src/rag-core/tests/test_eval.py -q
```
