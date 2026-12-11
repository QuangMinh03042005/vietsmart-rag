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

| Metric   | Công thức                                            | Ý nghĩa                 |
| -------- | ---------------------------------------------------- | ----------------------- |
| Recall@k | số câu có hit đúng trong top k / số câu trả lời được | tìm ra được chưa        |
| MRR      | trung bình `1/rank` của hit đúng đầu tiên            | đúng ở hạng mấy         |
| abstain  | tỉ lệ câu ngoài phạm vi có `weak_match`              | có biết mình không biết |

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
uv run python scripts/filter_gold.py src/rag-core/eval/gold_v2.json --force
```

- Câu sinh ra ở trạng thái tự động; phải review tay trước khi coi là gold chuẩn.
- `answer_contains` được kiểm tra tự động (phải xuất hiện nguyên văn trong chunk).
- 10 câu ngoài phạm vi được thêm cố định.
- `filter_gold.py` loại câu meta ("bài viết này", "liên kết ngoài"...) và câu chứa đáp án trong
  chính câu hỏi. Lần chạy 11/12: sinh 84 câu → giữ **80** (70 trả lời được + 10 ngoài phạm vi).

## 5. Kết quả gold_v2 (111 câu: 101 trả lời được + 10 ngoài phạm vi)

Corpus: 21 tài liệu (14 Wikipedia + 7 PDF pháp lý), **1.039 chunk**; gold tự sinh bằng
`scripts/make_gold.py` + lọc `filter_gold.py`, **chưa review tay từng câu**.

| split     | Recall@1 | Recall@5 | Recall@10 | MRR   | citation_hit | abstain |
| --------- | -------- | -------- | --------- | ----- | ------------ | ------- |
| all (111) | 0.921    | 0.990    | 0.990     | 0.945 | 0.980        | 0.000   |
| dev (80)  | 0.925    | 0.985    | 0.985     | 0.951 | 0.970        | 0.000   |
| test (31) | 0.912    | 1.000    | 1.000     | 0.932 | 1.000        | 0.000   |

- `citation_hit`: tỉ lệ câu có `answer_contains` nằm trong chunk top-k — cao vì câu sinh từ chính
  chunk; không thay thế đánh giá answer của LLM.
- **abstain = 0**: 10 câu ngoài phạm vi vẫn có top dense ≥ 0.5 trên corpus 1.039 chunk → ngưỡng 0.35
  và 0.5 đều không bắt. Cần ngưỡng riêng hoặc classifier cho bước answer.
- Corpus đa miền (công nghệ, pháp luật, y tế, giáo dục…) nên khó hơn bộ 98 chunk trước đó.
- Test là holdout: không dùng để chỉnh trọng số.

### 5.1 Biểu đồ

![Metrics theo split](figures/eval_metrics.png)

- Recall@1/5/10, MRR, citation_hit, abstain theo all/dev/test.

![Phân bố hạng](figures/eval_rank.png)

- Hạng của chunk đúng đầu tiên; cột "miss" = không có trong top-10.

![Recall@1 theo tài liệu](figures/eval_per_doc.png)

- Tài liệu yếu top-1; dùng để chọn tài liệu cần bổ sung chunk/eval.

![OCR CER/WER](figures/ocr_metrics.png)

- Từ `scripts/ocr_eval.py` (synthetic); không đại diện scan thật.

Vẽ lại: `uv run python scripts/plot_eval.py`.

### 5.2 Bộ 21 câu smoke (lịch sử, 98 chunk)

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

- Bộ câu hỏi **tự soạn** khi đọc chunk, không phải benchmark công khai.
- Chỉ có 7 văn bản / 98 chunk → retrieval dễ hơn thực tế rất nhiều.
- Nhóm "dễ" dùng lại từ ngữ của tiêu đề Điều nên gần như khớp từ khoá trực tiếp.
- 3 câu ngoài phạm vi không đủ để chốt ngưỡng `weak_match`.
- Không dùng bộ này để **tune hàng loạt** tham số (overfit 21 câu).

## 6. Kiểm chứng

```powershell
uv run pytest src/rag-core/tests/test_eval.py -q
```
