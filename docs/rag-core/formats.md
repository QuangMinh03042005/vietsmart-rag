# Định dạng tài liệu — reader & PageText

## 1. Hỗ trợ

- PDF text layer: pymupdf4llm, số trang thật, `kind=pdf_text`; PDF scan: Surya OCR, số trang thật,
  `kind=pdf_scan`, `source=ocr`.
- DOCX (python-docx): "trang" luôn = 1, đi theo thứ tự `document.xml`; XLSX (openpyxl): mỗi sheet
  một trang (thứ tự sheet), `data_only=True` lấy giá trị đã tính.
- PPTX (python-pptx): mỗi slide một trang, title → heading, table → markdown. HTML (lxml): mỗi H1/H2
  là trang mới, bỏ script/style/nav/footer/aside, footnote `sup.reference`/`sup.noprint` (tránh
  trùng trích dẫn `[n]`) và `ol.references`; đọc UTF-8 trước khi parse. Markdown: mỗi heading `#` là
  trang mới. CSV: header + 300 dòng/trang, bảng markdown escape `|`. TXT/EML: 1 trang; EML lấy
  `text/plain`, subject giải mã RFC2047.

`readers.read_document_pages` chọn reader theo đuôi; `ingest_file` ghi `documents.kind` tương ứng
(`pdf_text|pdf_scan|mixed|docx|xlsx|pptx|html|md|csv|txt|eml`).

## 2. Chi tiết & giới hạn

- **DOCX**: style `Heading N`/`Title` → markdown `#…`; bảng → markdown table; không có số trang thật
  → citation dựa `section_path`. **XLSX**: ô trống đệm đủ cột; merged cell chỉ giữ giá trị ô đầu;
  file chưa mở trong Excel có thể trả `None` cho ô công thức. **HTML**: file phải UTF-8.
- API upload nhận multipart các đuôi trên; kiểm tra magic `%PDF` hoặc `PK` (OOXML).
- Không hỗ trợ: `.doc`/`.xls` cũ, header/footer/text box/comment/tracked changes, HTML chạy JS,
  attachment trong EML, OCR ảnh nhúng trong DOCX/XLSX. Định dạng không phải PDF không có "trang"
  thật → citation không trả số trang chính xác. Bảng rất rộng thành một dòng markdown dài; chunker
  chỉ cắt bảng khi > 6000 ký tự.
- Dùng: `uv run rag-core "hop-dong.docx" --show 3`; `uv run rag-core --ingest data/raw/corpus` (quét
  đệ quy các đuôi trên).
