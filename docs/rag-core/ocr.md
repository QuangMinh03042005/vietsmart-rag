# OCR cho PDF scan — Surya 2.5

## 1. Chọn engine (đo trên trang 16 Quy chế, ảnh render, text layer làm ground truth)

| Engine                                      | Tốc độ CPU     | CER       | Bắt `Điều N` | Kết luận                                          |
| ------------------------------------------- | -------------- | --------- | ------------ | ------------------------------------------------- |
| PaddleOCR 3.8 / PP-OCRv6 medium (`lang=vi`) | 79s/trang      | 15.2%     | 0            | loại: mất dấu, oneDNN lỗi Windows phải tắt mkldnn |
| PaddleOCR + latin rec                       | 33s/trang      | 15.1%     | 0            | loại                                              |
| RapidOCR PP-OCRv6 (`vi`)                    | 3.4s/trang     | 15.4%     | 0            | nhanh nhưng sai dấu                               |
| **Surya 2.5 (GGUF, llama.cpp)**             | **111s/trang** | **0.29%** | **2**        | chọn; conf 0.992                                  |
| Surya 2.5 Q8 @200 DPI                       | 160s/trang     | 0.29%     | 2            | Q8 không nhanh hơn                                |

- Ảnh render đã kiểm tra trực quan: đủ dấu. Vậy lỗi 15% của họ PP-OCR là ở model nhận dạng.
- End-to-end qua CLI (`--ocr`) trên 1 trang scan giả lập: 3 chunk, section **Điều 16** và **Điều
  17** được nhận đúng, 111.6s cho cả parse + OCR 1 trang.
- Qua API nền (`background=true` → `/v1/jobs`): `kind=pdf_scan`, `scan_pages=1`, `ocr_engine=surya`,
  3 chunk, `verified=true`, `confidence=0.991`, section Điều 16/17 đúng.
- Surya weights: **OpenRAIL-M (modified)**; cần `transformers < 5.18` (5.18+ decode dấu thành
  U+FFFD), và binary `llama-server` native.
- Đo trên **synthetic** (render từ PDF text), chưa có scan thật; scan mờ/nghiêng sẽ kém hơn.

## 2. Cài đặt

```powershell
uv sync --extra ocr          # surya-ocr + psutil (không kéo vào base)
# tải llama.cpp CPU build (Windows x64), ví dụ build b13171
# https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-win-cpu-x64.zip
# set trong .env:
# RAGCORE_OCR_ENGINE=surya
# RAGCORE_LLAMA_SERVER=D:\tools\llama\llama-server.exe
```

Lần OCR đầu, Surya tự tải GGUF `surya-2.5.gguf` (1.18GB) + `surya-2.5-mmproj.gguf` (207MB) từ
Hugging Face vào cache. Model bge-m3 dùng `transformers 5.17.0` (đã kiểm chứng vẫn trả vector 1024d,
norm 1.0).

## 3. Luồng xử lý

```text
pdf.read_pdf_pages(ocr=True)
 ├─ mỗi trang: page.get_text() < ocr_min_page_chars -> đánh dấu cần OCR
 ├─ trang text: pymupdf4llm như cũ (source=text)
 ├─ trang scan: render @ ocr_dpi -> SuryaEngine.read_page -> block -> markdown (source=ocr)
 ├─ lưu ảnh trang: data/rag-core/pages/<sha256>/p0001.png (mặc định bật)
 └─ PageText(page_no, markdown, source, confidence, ocr_engine)
```

- OCR chạy **đồng bộ** trong ingest; 1 trang ~2 phút CPU. 27 trang scan ~50 phút.
- Ảnh trang nằm ở `data/rag-core/pages/<sha>/`; xoá theo tài liệu khi `DELETE`, hoặc toàn bộ bằng
  `rag-core --clean-pages`.
- Giới hạn: `RAGCORE_OCR_MAX_PAGES` (200), `RAGCORE_OCR_MIN_PAGE_CHARS` (200), `RAGCORE_OCR_DPI`
  (200), `RAGCORE_OCR_MIN_CONFIDENCE` (0.75, chưa nối vào citation).
- Không bật OCR mà gặp trang scan → `PdfTextError` nêu rõ số trang, hướng dẫn bật.

## 4. Windows

Surya 0.24 quản lý process theo POSIX (`os.waitpid`/`os.WNOHANG`); `ocr/surya_engine.py` có shim nhỏ
(`psutil.pid_exists`) trước khi import Surya. Có thể gặp cảnh báo dừng server lúc thoát
(`WinError 87`); OCR vẫn hoàn tất. Nếu chạy `llama-server` thủ công, đặt `SURYA_INFERENCE_URL` để
Surya attach, bỏ hẳn shim.

## 5. Đánh giá OCR

```powershell
uv run python scripts/ocr_eval.py --pages 6 --dpi 200
```

- So OCR với text layer của chính PDF (render → OCR → CER/WER), ghi `data/rag-core/ocr_eval.json`;
  mỗi trang in giây + CER + WER.
- Đây là **synthetic**: render sạch, không đại diện scan mờ/nghiêng; cần scan thật để kết luận.
- Metric: CER/WER chuẩn hoá khoảng trắng, edit distance ở `rag_core/ocr/metrics.py`.
- Đo thử 1 trang (4257-QĐ-UBND tr.1): **CER 3.77%, WER 4.1%, 79.8s** — cao hơn trang Quy chế vì
  header 2 cột của văn bản này bị đọc lẫn (đúng như backlog).

## 6. Trạng thái

Đã có: schema v2 (`pages`, `kind`, `verified`, `confidence`), cảnh báo scan trong prompt/citation,
ingest nền qua `POST /v1/documents?background=true` + `GET /v1/jobs/{id}`.

Đã có thêm: `scripts/ocr_eval.py` (CER/WER) và `scripts/setup_llama_cpp.py`.

Chưa có: xử lý 2 cột/bảng trong scan, deskew, chữ viết tay.

## 7. Kiểm chứng

```powershell
uv run pytest src/rag-core/tests/test_ocr.py -q
uv run rag-core "<file-scan>.pdf" --ocr --show 3
```
