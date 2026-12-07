# markdown.py — tách markdown thành block

## 1. Vì sao phải tự viết

Markdown do pymupdf4llm sinh ra **không nhất quán**, nên không thể dựa vào marker:

| Hiện tượng           | Thực tế trong 7 PDF                                                             |
| -------------------- | ------------------------------------------------------------------------------- |
| Cùng một cấp heading | trang 1: `# **Điều 18. Điều chỉnh độ mật**`, trang 2: `Điều 2. ...` (không `#`) |
| Thẻ HTML lạ          | `# **<mark>Chương III</mark>**` (43 thẻ `<mark>` trong 1 file)                  |
| Block rác từ ảnh     | `<!-- Start of picture text --> ... <!-- End of picture text -->`               |
| Bold/italic          | `**...**`, `_..._`                                                              |

Vì vậy ta bỏ hết marker rồi phân loại theo **nội dung**.

## 2. Quy trình

```text
markdown của 1 trang
 ├─ cắt block theo dòng trống
 ├─ clean_block(): bỏ picture text, comment, thẻ, ** __ _, # , backtick, gộp space
 └─ _classify(): nhìn dòng đầu để gán BlockKind
```

## 3. Sáu loại block

| Kind        | Nhận diện                 | Dùng để                         |
| ----------- | ------------------------- | ------------------------------- |
| `chapter`   | `^chương\s+(?:[ivxlc]+    | \d+)\b` và ≤ 80 ký tự           | đổi `section_path`    |
| `article`   | `^điều\s+\d+\s*[.:]`      | mốc cắt chunk chính             |
| `clause`    | `^(?:\d+[.)]              | [a-zđ]\))\s`                    | ranh giới mềm khi cắt |
| `heading`   | dòng gốc bắt đầu bằng `#` | lấy tên chương, tiêu đề văn bản |
| `table`     | dòng gốc bắt đầu bằng `   | `                               | giữ nguyên, không cắt |
| `paragraph` | còn lại                   | nội dung thường                 |

Thứ tự kiểm tra trong `_classify`: bảng → chương → điều → heading → khoản → đoạn. Chương/điều phải
trước heading vì `# Chương I` vừa là heading vừa là chapter.

## 4. Chi tiết dễ sai

- **Picture text**: bỏ **cả khối** vì nội dung bên trong là chữ bịa đọc từ logo/con dấu, không phải
  văn bản. Chỉ xoá thẻ `<!-- -->` sẽ giữ lại rác.
- **Bảng**: các dòng bắt đầu bằng `|` được nối bằng `\n` để giữ cấu trúc; block thường nối bằng dấu
  cách vì pymupdf4llm đã gộp dòng bị wrap.
- **"Chương trình..."** không phải chapter: regex yêu cầu số hoặc số La Mã.
- **Điều mất heading** (đã gặp với Điều 6 và 10 của Quy chế): nội dung sẽ nhập vào Điều trước. Không
  sửa bằng heuristic vì dễ cắt sai.
- `is_heading` và `is_table` tính trên **dòng gốc trước khi clean**.

## 5. Kiểm chứng

```bash
.\.venv\Scripts\python.exe -m pytest src/rag-core/tests/test_markdown.py -q
```
