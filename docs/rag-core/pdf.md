# pdf.py — đọc PDF text layer

## 1. Vai trò & tham số pymupdf4llm

Chuyển PDF thành `list[PageText]`, mỗi trang giữ markdown riêng để chunk/trích dẫn biết nội dung ở
trang nào. Không OCR.

- `page_chunks=True`: trả từng trang kèm `metadata.page_number` (1-based).
- `use_ocr=False`: OCR có sẵn sinh chữ bịa từ logo/con dấu ("`LPN= a`"…).
- `header=False`, `footer=False`: bỏ banner lặp giữa trang (ỦY BAN NHÂN DÂN, số trang). Đo thực tế:
  27 trang mất 5.8s, không cần mạng/GPU.

## 2. Hàm & bẫy

- `read_pdf_pages(path)` → `list[PageText]` đã chuẩn hoá qua `normalize_text`;
  `write_markdown(pages, target)` → file có `<!-- page N -->` để debug. `PageText` bất biến:
  `page_no`, `markdown` (+ `source`, `confidence`, `ocr_engine` — xem [formats.md](formats.md)).
- **PDF scan** (không text layer): tổng ký tự < `MIN_TEXT_CHARS = 200` → raise `PdfTextError` nêu rõ
  cần OCR; không trả chunk rỗng. PDF mã hoá: bọc lỗi pymupdf thành `PdfTextError` kèm tên file.
- **Kiểu trả về**: pymupdf4llm trả `list[dict]` không có kiểu → `cast` tại biên I/O này; phần còn
  lại không thấy `Any`. Markdown đầu ra không nhất quán giữa các trang — `markdown.py` chịu trách
  nhiệm, không phải `pdf.py`.
- `uv run rag-core --show 1 --save-md` → markdown ở `data/rag-core/md/<tên file>.md`; muốn đổi
  chunker thì re-chunk từ file này, không parse lại PDF.
