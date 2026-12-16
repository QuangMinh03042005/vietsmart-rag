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

## 5. Kết quả gold_v2 (155 câu: 122 trả lời được + 33 ngoài phạm vi)

Corpus hiện tại: 99 tài liệu (42 Wikipedia + 57 PDF pháp lý), **5.847 chunk**.

### 5.1 Dọn gold

- Bỏ **34 câu**: 22 câu đợt dọn đầu (sai/tautology/trùng lặp) + 12 câu đợt sinh thứ hai (meta web,
  đáp án dính bảng, trùng câu âm, "hiện nay"...). Lý do từng câu: `eval/gold_drop.json`.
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

### 5.2 Mở rộng corpus (16/12/2026)

- 21 → **99 tài liệu** (42 Wikipedia + 57 PDF pháp lý, thêm 50 PDF Công báo); 1.039 → **5.847
  chunk**.
- 3 PDF bị loại vì có 1 trang không có text layer (không OCR).
- Cùng 116 câu gold, trước/sau:

| chỉ số (all)        | 21 tài liệu | 99 tài liệu |
| ------------------- | ----------- | ----------- |
| Recall@1            | 0.916       | 0.904       |
| Recall@5            | 0.976       | 0.976       |
| Recall@10           | 0.988       | 0.976       |
| MRR                 | 0.942       | 0.931       |
| citation_hit        | 0.976       | 0.964       |
| abstain (dense 0.5) | 0.303       | 0.091       |

- Theo split mới — dev: R@1 0.885, R@5 0.981, R@10 0.981, MRR 0.921; test: R@1 0.935, R@5 0.968,
  R@10 0.968, MRR 0.946.
- Retrieval gần như giữ nguyên dù kho lớn 5,6 lần; abstain dense sụp (xem 5.5 và 5.6).
- Bổ sung gold đợt 2 (17/12): +39 câu dương (pháp lý 15 → 36, phủ 20 → 37 tài liệu). Trên 155 câu:

| split        | Recall@1 | Recall@5 | Recall@10 | MRR   | citation_hit | abstain (dense) |
| ------------ | -------- | -------- | --------- | ----- | ------------ | --------------- |
| all (122+33) | 0.877    | 0.959    | 0.967     | 0.912 | 0.951        | 0.091           |
| dev (80+19)  | 0.850    | 0.950    | 0.963     | 0.893 | 0.938        | 0.105           |
| test (42+14) | 0.929    | 0.976    | 0.976     | 0.948 | 0.976        | 0.071           |

- R@1 0.904 → 0.877 khi gold khó hơn (câu mới chủ yếu từ luật dài chưa từng test); test giữ 0.929.
- Phân bố domain: pháp lý 36, công nghệ 41, y tế 10, giáo dục 10, địa lý 7…; difficulty: fact 90,
  number 15, reason 11, date 6.

### 5.3 Biểu đồ

![Metrics theo split](figures/eval_metrics.png)

- Recall@1/5/10, MRR, citation_hit, abstain theo all/dev/test.

![Phân bố hạng](figures/eval_rank.png)

- Hạng của chunk đúng đầu tiên; cột "miss" = không có trong top-10.

![Recall@1 theo tài liệu](figures/eval_per_doc.png)

- Tài liệu yếu top-1; dùng để chọn tài liệu cần bổ sung chunk/eval.

![OCR CER/WER](figures/ocr_metrics.png)

- Từ `scripts/ocr_eval.py` (synthetic); không đại diện scan thật.

Vẽ lại: `uv run python scripts/plot_eval.py`.

### 5.4 Bộ 21 câu smoke (lịch sử, 98 chunk)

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

### 5.5 Ngưỡng abstain

Gold có **33 câu ngoài phạm vi** chia 3 nhóm: thời sự (10), cùng chủ đề nhưng không có trong tài
liệu (17), tiền đề sai (6). Quét ngưỡng dense-only trên 155 câu:

| top_dense | abstain recall | false abstain | precision | F1    |
| --------- | -------------- | ------------- | --------- | ----- |
| 0.50      | 0.091          | 0.008         | 0.750     | 0.162 |
| 0.55      | 0.333          | 0.074         | 0.550     | 0.415 |
| 0.60      | 0.545          | 0.213         | 0.409     | 0.468 |
| 0.65      | 0.727          | 0.434         | 0.312     | 0.436 |

![Quét ngưỡng abstain](figures/abstain_curve.png)

- Không ngưỡng nào đạt "recall cao, chặn nhầm thấp": câu âm cùng chủ đề có dense 0.65–0.77 và
  coverage từ khoá ~1.0, trùng với câu dương.
- Chọn **0.5** (`WEAK_MATCH_DENSE`): chặn ~30% câu âm, **0%** câu dương. Phần còn lại do lớp LLM tự
  từ chối (`KHÔNG_TÌM_THẤY`) xử lý.
- Margin top1−top2 không tách tốt hơn: F1 tốt nhất 0.471 ở ngưỡng 0.64, margin 0.
- Quét lại: `uv run python scripts/tune_abstain.py`.

### 5.6 Abstain end-to-end (33 âm + 122 dương)

Chạy đúng đường trả lời thật (`rag.answer`, top_k=5): ngưỡng dense + LLM tự từ chối (gold 155 câu).

| nhóm câu âm | bị chặn | tổng   | tỉ lệ     |
| ----------- | ------- | ------ | --------- |
| thời sự     | 9       | 10     | 0.90      |
| cùng chủ đề | 10      | 17     | 0.59      |
| tiền đề sai | 6       | 6      | 1.00      |
| **tổng**    | **25**  | **33** | **0.758** |

- **False refusal 4/122 = 3.3%**: `g064` weak_match; `g113`, `g119`, `g164` LLM từ chối;
  citation_rate 1.00.
- Lý do chặn: `llm_empty` 25, `weak_match` 4.
- 8 câu lọt: 7 câu "cùng chủ đề" (GDP, Thủ tướng, sinh viên ĐHQG, nhiệt độ tháng 7, nước biển 2100,
  Paris 2015, Luật Đất đai) và `u083` (đăng ký kết hôn có yếu tố nước ngoài).
- 10 câu pháp lý mới timeout 60s (`llm_error`) với context dài; chạy lại với
  `RAGCORE_LLM_TIMEOUT=300` thì LLM trả lời hết → không tính là chặn.
- Trước/sau: 21 tài liệu 0.848 (chặn nhầm 3.6%) → 99 tài liệu **0.758** (chặn nhầm 3.3% khi gold 155
  câu). Kho lớn hơn làm câu âm khó tách hơn; ngưỡng dense chỉ còn 0.09, lớp LLM gánh phần lớn.
- Muốn cao hơn phải kiểm chứng entailment theo từng vế câu hỏi, không phải chỉnh ngưỡng.
- Chạy: `uv run python scripts/eval_answer.py` (resume, ghi từng câu); chi tiết
  `data/rag-core/answer_eval.json`.

## 6. Giới hạn (đọc trước khi trích số)

- Gold **tự sinh** từ chunk; 34 câu đã duyệt bỏ nhưng phần còn lại chưa đọc từng câu.
- 33 câu ngoài phạm vi (14 ở test) chưa phủ hết mọi kiểu câu ngoài phạm vi.
- Câu hỏi vẫn tập trung ở trang 1–3 (88/122 câu); trang sâu của các luật dài ít câu.
- Chỉ 26/122 câu có `section_path` thật; phần lớn chỉ kiểm tra đúng tài liệu/trang.
- Không dùng bộ này để **tune hàng loạt** tham số.

## 7. Kiểm chứng

```powershell
uv run pytest src/rag-core/tests/test_eval.py -q
```
