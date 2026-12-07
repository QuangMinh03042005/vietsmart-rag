# pdf.py — đọc PDF text layer

## 1. Vai trò

Chuyển PDF thành `list[PageText]`, mỗi trang giữ markdown riêng để chunk và trích dẫn biết nội dung
nằm ở trang nào. Không OCR.

## 2. Bốn tham số của pymupdf4llm và lý do

| Tham số       | Giá trị | Lý do                                                              |
| ------------- | ------- | ------------------------------------------------------------------ |
| `page_chunks` | `True`  | trả từng trang kèm `metadata.page_number` (1-based)                |
| `use_ocr`     | `False` | bật OCR sẽ sinh chữ bịa từ logo/con dấu: "`LPN= a`", "`13( Siedz`" |
| `header`      | `False` | bỏ banner lặp giữa các trang (ỦY BAN NHÂN DÂN, số trang)           |
| `footer`      | `False` | như trên                                                           |

Đo thực tế: 27 trang mất 5.8s. Không cần mạng, không cần GPU.

## 3. Hàm

| Hàm                             | Vào          | Ra                                                 |
| ------------------------------- | ------------ | -------------------------------------------------- |
| `read_pdf_pages(path)`          | `Path`       | `list[PageText]` đã chuẩn hoá qua `normalize_text` |
| `write_markdown(pages, target)` | pages + đích | ghi file có `<!-- page N -->` để debug             |

`PageText` là dataclass bất biến: `page_no: int`, `markdown: str`.

## 4. Bẫy

- **PDF scan** (không có text layer): tổng ký tự < `MIN_TEXT_CHARS = 200` → raise `PdfTextError`.
  Thông điệp nói rõ cần OCR, v1 chưa hỗ trợ. Không trả chunk rỗng.
- **PDF mã hoá**: pymupdf ném lỗi → bọc thành `PdfTextError` kèm tên file.
- **Kiểu trả về**: pymupdf4llm trả `list[dict]` không có kiểu, nên `cast` ở đúng biên I/O này; phần
  còn lại của code không thấy `Any`.
- Markdown đầu ra **không nhất quán** giữa các trang — `markdown.py` chịu trách nhiệm, không phải
  `pdf.py`.

## 5. Kiểm chứng

```bash
..\..\.venv\Scripts\python.exe -m scripts.run_core --show 1 --save-md
```

Markdown lưu ở `data/rag-core/md/<tên file>.md`; muốn đổi chunker thì re-chunk từ file này, không
phải parse lại PDF.
