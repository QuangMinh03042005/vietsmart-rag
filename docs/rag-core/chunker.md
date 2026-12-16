# chunker.py — gom block thành chunk

## 1. Vai trò

`list[PageText]` → `list[Chunk]`: đơn vị đem embed và trả về khi search, phải đủ ngữ nghĩa và biết
thuộc Điều nào, trang nào.

## 2. State machine (`chunk_document`)

- `chapter`: flush chunk đang dở, đổi `chapter`, xoá `article`. `heading` ngay sau `chapter` được
  nối vào tên chương: `Chương I - QUY ĐỊNH CHUNG`.
- `article`: flush, `section_path = "<chapter> > <điều>"`, thêm heading vào chunk. Còn lại: `add()`
  — cắt nếu vượt `max_chars`.
- `section_path` ví dụ: `Chương I - QUY ĐỊNH CHUNG > Điều 3. Giải thích từ ngữ`. Văn bản không có
  Chương/Điều (QĐ 2 trang) thì `section_path = title`.

## 3. Quy tắc cắt

- **1200 ký tự** (≈ 400 token bge-m3) — giới hạn để CPU nhanh và không vượt `max_seq_length`.
- Kiểm tra **trước khi thêm** block: `size + len(block) > max` → flush; chunk gần như luôn ≤ 1200,
  trừ khi một block đơn lẻ dài hơn.
- **Overlap theo block**, không theo ký tự: giữ tối đa 2 block cuối có tổng ≤ 150 ký tự (cắt theo ký
  tự sẽ chẻ đôi câu/khoản).
- **Bảng không bị cắt theo `max_chars`** (giữ cấu trúc), nhưng bảng dài hơn `MAX_TABLE_CHARS = 6000`
  được cắt theo **dòng**, lặp lại 2 dòng header mỗi mảnh — tránh vượt 8192 token của bge-m3 bị
  truncate.
- Block quá dài (paragraph dính) cắt tại ranh giới khoản `1.` / `a)`, rồi tới câu, cuối cùng cắt
  cứng.
- Chunk **được phép vắt qua trang**; `page_from`/`page_to` cho trích dẫn `tr. 12–13`. Chunk < 30 ký
  tự bị bỏ (số hiệu, ngày tháng rời rạc).

## 4. Bẫy & kiểm chứng

- **Chunk #0 là phần thể thức** (ỦY BAN NHÂN DÂN, số QĐ, ngày) — cố ý giữ vì chứa số quyết định và
  trích yếu; nhiễu khi search thì lọc ở bước index.
- **Điều 6, 10 mất heading** trong Quy chế → nội dung nằm ở chunk của Điều trước. **Overlap lặp**
  giữa 2 chunk liền kề là đúng thiết kế. Chương tiêu đề 2 dòng: chỉ nối heading **ngay sau**
  chapter.
- `uv run rag-core --save-chunks --show 0` (ghi `data/rag-core/chunks/`); `--save-md` ghi markdown
  đã parse. Test:
  `uv run pytest src/rag-core/tests/test_chunker.py src/rag-core/tests/test_dump.py -q`
