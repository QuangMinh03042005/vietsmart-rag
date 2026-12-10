# chunker.py — gom block thành chunk

## 1. Vai trò

`list[PageText]` → `list[Chunk]`. Chunk là đơn vị đem đi embed và trả về khi search, nên phải đủ ngữ
nghĩa và biết mình thuộc Điều nào, trang nào.

## 2. State machine (hàm `chunk_document`)

| Gặp block                    | Hành động                                                            |
| ---------------------------- | -------------------------------------------------------------------- |
| `chapter`                    | flush chunk đang dở, đổi `chapter`, xoá `article`                    |
| `heading` ngay sau `chapter` | nối vào tên chương: `Chương I - QUY ĐỊNH CHUNG`                      |
| `article`                    | flush, `section_path = "<chapter> > <điều>"`, thêm heading vào chunk |
| còn lại                      | `add()` — cắt nếu vượt `max_chars`                                   |

`section_path` ví dụ: `Chương I - QUY ĐỊNH CHUNG > Điều 3. Giải thích từ ngữ`. Văn bản không có
Chương/Điều (QĐ 2 trang) thì `section_path = title`.

## 3. Quy tắc cắt

- **1200 ký tự** (≈ 400 token bge-m3) — giới hạn thực tế để CPU còn nhanh và không vượt
  `max_seq_length` của model.
- Kiểm tra **trước khi thêm** block: `size + len(block) > max` → flush. Nhờ vậy chunk gần như luôn ≤
  1200, trừ trường hợp một block đơn lẻ dài hơn.
- **Overlap theo block**, không theo ký tự: giữ tối đa 2 block cuối có tổng ≤ 150 ký tự. Cắt theo ký
  tự sẽ chẻ đôi câu/khoản, mất ngữ nghĩa.
- **Bảng không bị cắt theo `max_chars`** (giữ cấu trúc), nhưng bảng dài hơn `MAX_TABLE_CHARS = 6000`
  được cắt theo **dòng**, lặp lại 2 dòng header ở mỗi mảnh — tránh vượt giới hạn 8192 token của
  bge-m3 bị truncate im lặng.
- Block quá dài (paragraph dính) được cắt tại ranh giới khoản `1.` / `a)`, nếu không có thì cắt tại
  câu, cuối cùng mới cắt cứng.
- Chunk **được phép vắt qua trang** (một Điều luật thường dài hơn 1 trang); `page_from`/`page_to`
  cho biết khoảng trang để trích dẫn `tr. 12–13`.
- Chunk < 30 ký tự bị bỏ (số hiệu, ngày tháng rời rạc).

## 4. Ví dụ thật

Input là 1 trang markdown của Quy chế (rút gọn):

```text
# **Chương I**

# **QUY ĐỊNH CHUNG**

# **Điều 3. Giải thích từ ngữ**

1. Bí mật nhà nước là thông tin có nội dung quan trọng...

2. Bảo vệ bí mật nhà nước là việc các cơ quan, tổ chức...
```

Output:

```text
Chunk(
  ordinal=2,
  text="Điều 3. Giải thích từ ngữ\n1. Bí mật nhà nước...\n2. Bảo vệ bí mật...",
  page_from=1, page_to=2,
  section_path="Chương I - QUY ĐỊNH CHUNG > Điều 3. Giải thích từ ngữ",
)
```

## 5. Bẫy đã gặp

- **Chunk #0 là phần thể thức** (ỦY BAN NHÂN DÂN, số QĐ, ngày). Cố ý giữ vì chứa số quyết định và
  trích yếu; nếu thấy nhiễu khi search thì lọc ở bước index.
- **Điều 6, 10 mất heading** trong Quy chế → nội dung nằm ở chunk của Điều trước.
- **Overlap tạo nội dung lặp** giữa 2 chunk liền kề — đúng thiết kế, không phải bug.
- Chương có tiêu đề 2 dòng: chỉ nối heading **ngay sau** chapter.

## 6. Xuất chunk để review

```powershell
uv run rag-core --save-chunks --show 0
```

Ghi ra `data/rag-core/chunks/` (đã gitignore):

| File                | Dùng để                                                            |
| ------------------- | ------------------------------------------------------------------ |
| `_summary.json`     | số trang/chunk/section, dài tb/max của từng tài liệu               |
| `<tên>.chunks.json` | mảng chunk đầy đủ, `ensure_ascii=False`, đúng thứ tự               |
| `<tên>.chunks.md`   | bản đọc: `[#n] tr.A–B · N ký tự` + section + text trong code block |

JSON dùng lại cho `store.py` sau này; Markdown để mắt người soát ranh giới Điều/Khoản và phát hiện
chunk lẫn phần thể thức.

## 7. Kiểm chứng

```bash
uv run pytest src/rag-core/tests/test_chunker.py -q
uv run rag-core --show 3
```

Đo trên 7 PDF: 98 chunk; Quy chế 27 trang → 71 chunk, 26/26 Điều đúng section.
