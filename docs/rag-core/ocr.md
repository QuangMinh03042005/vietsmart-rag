# OCR cho PDF scan — Surya 2.5

## 1. Chọn engine

Đo trên trang 16 Quy chế (ảnh render, text layer làm ground truth): PaddleOCR 3.8/PP-OCRv6
(`lang=vi`) 79s/trang, CER 15.2%, bắt 0 "Điều N"; RapidOCR PP-OCRv6 3.4s/trang, CER 15.4%, bắt 0;
**Surya 2.5 (GGUF, llama.cpp)** 111s/trang, **CER 0.29%**, bắt 2. Chọn Surya: end-to-end `--ocr` 1
trang scan giả lập → 3 chunk, đúng Điều 16/17, 111.6s; qua API nền: `kind=pdf_scan`, `scan_pages=1`,
`verified=true`, `confidence=0.991`. Weights OpenRAIL-M (modified); cần `transformers < 5.18` (5.18+
decode dấu thành U+FFFD) + binary `llama-server` native. Đo trên synthetic — scan mờ/nghiêng sẽ kém
hơn.

## 2. Cài đặt

```powershell
uv sync --extra ocr
uv run python scripts/setup_llama_cpp.py --dest tools/llama
# .env: RAGCORE_OCR_ENGINE=surya, RAGCORE_LLAMA_SERVER=<repo>\tools\llama\llama-server.exe
```

Lần đầu tải GGUF `surya-2.5.gguf` (1.18GB) + `surya-2.5-mmproj.gguf` (207MB); bge-m3 vẫn chạy với
`transformers 5.17.0`.

## 3. Luồng xử lý

```text
pdf.read_pdf_pages(ocr=True)
 ├─ trang: page.get_text() < ocr_min_page_chars → cần OCR
 ├─ trang text: pymupdf4llm (source=text)
 ├─ trang scan: render @ ocr_dpi → SuryaEngine.read_page → markdown (source=ocr)
 ├─ lưu ảnh data/rag-core/pages/<sha256>/p0001.png (xoá bằng --clean-pages)
 └─ PageText(page_no, markdown, source, confidence, ocr_engine)
```

OCR chạy đồng bộ (~2 phút/trang CPU) → nên chạy nền `POST /v1/documents?background=true` hoặc CLI
`--ocr`. Env: `RAGCORE_OCR_MAX_PAGES=200`, `RAGCORE_OCR_MIN_PAGE_CHARS=200`, `RAGCORE_OCR_DPI=200`,
`RAGCORE_OCR_MIN_CONFIDENCE=0.75`. Không bật OCR gặp trang scan → `PdfTextError` nêu số trang.

## 4. Windows & đánh giá

- Surya 0.24 quản lý process kiểu POSIX; `ocr/surya_engine.py` shim `psutil.pid_exists` trước khi
  import. Có thể thấy `WinError 87` lúc thoát — OCR vẫn xong. Chạy `llama-server` thủ công thì đặt
  `SURYA_INFERENCE_URL` để attach.
- `uv run python scripts/ocr_eval.py --pages 6 --dpi 200` → CER/WER so text layer, ghi
  `data/rag-core/ocr_eval.json`; synthetic nên chưa thay được scan thật. Chưa có: xử lý 2 cột/bảng
  trong scan, deskew, chữ viết tay.
- Test: `uv run pytest src/rag-core/tests/test_ocr.py -q`; `rag-core "<scan>.pdf" --ocr --show 3`.
