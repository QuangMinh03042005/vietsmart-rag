# markdown.py — tách markdown thành block

## 1. Vì sao phải tự viết

Markdown do pymupdf4llm sinh ra **không nhất quán**: cùng cấp heading nhưng trang 1 có
`# **Điều 18. ...**`, trang 2 chỉ `Điều 2. ...` (không `#`); thẻ HTML lạ (`<mark>`); block rác
`<!-- Start of picture text -->…<!-- End of picture text -->` từ ảnh/logo; `**bold**`, `_italic`. Vì
vậy bỏ hết marker rồi phân loại theo **nội dung**.

## 2. Quy trình & loại block

```text
markdown 1 trang → cắt block theo dòng trống
  → clean_block(): bỏ picture text, comment, thẻ, ** __ _, #, backtick, gộp space
  → _classify(): dòng đầu → BlockKind
```

Thứ tự kiểm tra: bảng → chương → điều → heading → khoản → đoạn (chương/điều phải trước heading vì
`# Chương I` vừa là heading vừa là chapter).

- `chapter`: `^chương\s+(?:[ivxlc]+|\d+)\b`, ≤ 80 ký tự → đổi `section_path`.
- `article`: `^điều\s+\d+\s*[.:]` → mốc cắt chunk chính.
- `clause`: `^(?:\d+[.)]|[a-zđ]\))\s` → ranh giới mềm khi cắt.
- `heading`: dòng gốc bắt đầu `#` → tên chương, tiêu đề văn bản.
- `table`: dòng gốc bắt đầu `|` → giữ nguyên, không cắt. `paragraph`: còn lại.

## 3. Chi tiết dễ sai & kiểm chứng

- **Picture text**: bỏ **cả khối** (chữ bịa đọc từ logo/con dấu); chỉ xoá thẻ `<!-- -->` sẽ giữ rác.
- **Bảng**: dòng `|` nối bằng `\n` để giữ cấu trúc; block thường nối bằng dấu cách vì pymupdf4llm đã
  gộp dòng bị wrap.
- **"Chương trình..."** không phải chapter: regex yêu cầu số hoặc số La Mã. **Điều mất heading**
  (Điều 6, 10 của Quy chế): nội dung nhập vào Điều trước; không sửa bằng heuristic vì dễ cắt sai.
  `is_heading` và `is_table` tính trên **dòng gốc trước khi clean**.
- Test: `uv run pytest src/rag-core/tests/test_markdown.py -q`.
