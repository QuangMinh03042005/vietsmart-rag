# Định dạng tài liệu — DOCX/XLSX

## 1. Hỗ trợ

| Định dạng      | Cách đọc    | `source` | "trang"         |
| -------------- | ----------- | -------- | --------------- |
| PDF text layer | pymupdf4llm | `text`   | số trang thật   |
| PDF scan       | Surya OCR   | `ocr`    | số trang thật   |
| DOCX           | python-docx | `docx`   | luôn = 1        |
| XLSX           | openpyxl    | `xlsx`   | số thứ tự sheet |

`reader.read_document_pages` chọn reader theo đuôi file; `ingest_file` ghi `documents.kind` tương
ứng (`pdf_text | pdf_scan | mixed | docx | xlsx | pptx | html | md | csv | txt | eml`).

## 2. DOCX

- Đi theo đúng thứ tự block trong `document.xml`: paragraph và table xen kẽ.
- Style `Heading N`/`Title` → markdown `#...`; paragraph thường giữ nguyên; bảng → markdown table.
- **Không có số trang thật** → `PageText.page_no = 1`; citation chỉ dựa `section_path`, không hứa
  "tr. N".
- Không hỗ trợ: header/footer, text box, ảnh (không OCR trong DOCX), comment, tracked changes.
- `.doc` (định dạng cũ) chưa hỗ trợ.

## 3. XLSX

- Mỗi sheet → một `PageText` (page_no = thứ tự sheet), markdown: heading tên sheet + bảng.
- `data_only=True`: lấy **giá trị đã tính**; file chưa từng mở trong Excel có thể trả `None` cho ô
  công thức.
- Ô trống được đệm để bảng đủ cột; merged cell chỉ giữ giá trị ô đầu.
- `.xls` (định dạng cũ) chưa hỗ trợ.

## 3.1 PPTX / HTML / Markdown / CSV / TXT / EML

- **PPTX**: mỗi slide một "trang"; title → heading, text frame → paragraph, table → markdown.
- **HTML**: bỏ script/style/nav/footer/aside; heading H1/H2 bắt đầu trang mới; bảng → markdown. File
  phải UTF-8 (thiếu `<meta charset>` cũng đọc đúng vì reader đọc text UTF-8 trước).
- **Markdown**: mỗi heading `#` là một "trang".
- **CSV**: header + 300 dòng/"trang", bảng markdown; ô có `|` được escape.
- **TXT/EML**: một trang; EML lấy `text/plain`, subject giải mã RFC2047.
- Giới hạn: HTML không chạy JS (chỉ nội dung tĩnh), EML không đọc attachment, CSV coi dòng đầu là
  header.

## 4. Cách dùng

```powershell
uv run rag-core "hop-dong.docx" --show 3
uv run rag-core "bang-ke.xlsx" --show 3
uv run rag-core --ingest            # quét cả data/raw/pdf (pdf/docx/xlsx)
# API: multipart với đuôi .pdf/.docx/.xlsx; magic kiểm tra %PDF hoặc PK
```

## 5. Giới hạn

- DOCX/XLSX không có "trang" thật nên tìm kiếm/citation không trả số trang chính xác.
- Bảng rất rộng thành một dòng markdown dài; chunker không cắt bảng (trừ khi > 6000 ký tự).
- Chưa hỗ trợ PPTX, CSV, HTML, Markdown, email.
- Nội dung là ảnh trong DOCX/XLSX không được OCR.
