# rag.py + llm.py — trả lời có trích dẫn

## 1. Pipeline

```text
câu hỏi
 └─ retrieve: hybrid search top_k (index.py)
     ├─ không có hit / top dense < ngưỡng → TỪ CHỐI (không gọi LLM)
     └─ có căn cứ → build_context ([1]…[k] + tài liệu/Điều/trang)
         └─ llm.chat / llm.stream_chat (OpenAI-compatible)
             ├─ model trả KHÔNG_TÌM_THẤY → TỪ CHỐI
             └─ câu trả lời + kiểm tra [n] → Answer(text, citations, refused, reason)
```

## 2. Prompt

```text
System: Bạn là trợ lý tra cứu văn bản pháp quy Việt Nam. Chỉ dùng NGỮ CẢNH được cung cấp.
- Trả lời ngắn gọn, đúng câu hỏi, bằng tiếng Việt.
- Sau mỗi ý phải ghi nguồn dạng [n] theo số ghi trong ngữ cảnh.
- Không suy đoán ngoài ngữ cảnh, không bịa số hiệu hay ngày tháng.
- Nếu ngữ cảnh không chứa câu trả lời, trả đúng một dòng: KHÔNG_TÌM_THẤY

User: NGỮ CẢNH
[1] (<tài liệu> | <Chương/Điều> | tr.<a>-<b>)
<nội dung chunk>
[2] …
CÂU HỎI: <câu hỏi>
```

Ngữ cảnh bị cắt theo `RAGCORE_MAX_CONTEXT_CHARS` (mặc định 6000) để prompt không phình.

## 3. Hai lớp từ chối

| Lớp       | Điều kiện                                                      | `reason`       | Gọi LLM?                       |
| --------- | -------------------------------------------------------------- | -------------- | ------------------------------ |
| Trước LLM | không có hit                                                   | `no_hits`      | không                          |
| Trước LLM | top dense < `answer_min_dense` hoặc `weak_match` (dense < 0.5) | `weak_match`   | không                          |
| Sau LLM   | text rỗng hoặc bắt đầu bằng `KHÔNG_TÌM_THẤY`                   | `llm_empty`    | có                             |
| Sau LLM   | không có `[n]` nào                                             | `no_citation`  | có (vẫn trả text, cờ cảnh báo) |
| Sau LLM   | `[n]` ngoài khoảng 1..k                                        | `bad_citation` | có                             |

Số trong ngoặc lớn hơn 50 (vd. năm `[2016]`) **không** bị coi là citation, tránh cảnh báo giả. | Gọi
lỗi | timeout / 4xx / 5xx | `llm_error` | có |

Khi `refused=True`, `citations` rỗng — nguồn chỉ có nghĩa khi có câu trả lời.

## 4. Streaming

`answer_stream()` yield theo thứ tự:

```text
{"type": "citations", "citations": [...]}      # đầu tiên
{"type": "delta", "text": "..."}               # nhiều lần
{"type": "done", "refused": false, "reason": null}
```

Marker `KHÔNG_TÌM_THẤY` được **đệm 14 ký tự đầu** để không lộ ra UI: nếu model bắt đầu bằng marker
thì không phát delta nào, chỉ phát `done{refused: true}`.

## 5. Cấu hình

| Biến                        | Mặc định                        | Ý nghĩa                          |
| --------------------------- | ------------------------------- | -------------------------------- |
| `RAGCORE_LLM_BASE_URL`      | `http://localhost:11434/v1`     | Ollama/LM Studio/DeepSeek/OpenAI |
| `RAGCORE_LLM_API_KEY`       | rỗng                            | không gửi header nếu rỗng        |
| `RAGCORE_LLM_MODEL`         | `qwen3:4b-instruct-2507-q4_K_M` | model local đã test              |
| `RAGCORE_LLM_TIMEOUT`       | `60`                            | giây                             |
| `RAGCORE_LLM_TEMPERATURE`   | `0.1`                           | giữ thấp để bám context          |
| `RAGCORE_ANSWER_MIN_DENSE`  | `0.5`                           | ngưỡng từ chối trước LLM         |
| `RAGCORE_MAX_CONTEXT_CHARS` | `6000`                          | cắt ngữ cảnh                     |

## 6. Đo thực tế (Ollama local, qwen3:4b-instruct-2507-q4_K_M)

| Câu hỏi                                          | Kết quả                                                                        |
| ------------------------------------------------ | ------------------------------------------------------------------------------ |
| "Thời hạn bảo vệ bí mật nhà nước là bao lâu?"    | trả lời đúng 30/20/10 năm theo độ Tuyệt mật/Tối mật/Mật, kèm `[1]` trỏ Điều 16 |
| "Ai có thẩm quyền gia hạn…?" (stream)            | nguồn Điều 17, trả lời có `[1]`, stream chạy                                   |
| "Mức xử phạt vi phạm nồng độ cồn…?"              | `từ chối: weak_match`, không gọi LLM, top dense 0.398 < 0.5                    |
| Thời gian một lượt `--ask` (CLI, gồm nạp bge-m3) | **26.8s** trên máy CPU hiện tại                                                |
| Thời gian một lượt `--ask` (CLI, gồm nạp bge-m3) | **26.8s** trên máy CPU hiện tại                                                |

## 7. Hạn chế

- Một lớp retrieval duy nhất, chưa reranker; 5 chunk đầu vào.
- Ngưỡng 0.5 hiện dựa trên 3 câu ngoài phạm vi — chưa đủ chốt, có thể chỉnh qua env.
- Không có lịch sử hội thoại; mỗi câu hỏi độc lập.
- Model local nhỏ có thể trả lời thiếu ý; citation kiểm tra `[n]` chỉ ở mức hình thức, không xác
  minh nội dung.
- Chưa có retry/backoff khi Ollama bận.

## 8. Kiểm chứng

```powershell
uv run pytest src/rag-core/tests/test_llm.py src/rag-core/tests/test_rag.py -q
uv run rag-core --ask "Thời hạn bảo vệ bí mật nhà nước là bao lâu?"
uv run rag-core --ask "Ai có thẩm quyền gia hạn?" --stream
```

Test dùng `httpx.MockTransport`: không gọi mạng, không cần Ollama.
