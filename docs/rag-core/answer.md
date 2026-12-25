# rag.py + llm.py — trả lời có trích dẫn

## 1. Pipeline

```text
câu hỏi ─ retrieve: hybrid (+ reranker nếu bật) top_k → SearchHit[]
  ├─ không có hit / weak_match / top dense < ngưỡng → TỪ CHỐI (không gọi LLM)
  └─ có căn cứ → build_context ([1]…[k] + tài liệu/Điều/trang)
      └─ llm.chat / llm.stream_chat (OpenAI-compatible, retry lỗi tạm thời)
          ├─ KHÔNG_TÌM_THẤY → TỪ CHỐI
          └─ Answer(text, citations, refused, reason) + kiểm tra [n]
```

## 2. Prompt

System: trợ lý tra cứu văn bản pháp quy Việt Nam; chỉ dùng NGỮ CẢNH; trả lời ngắn, tiếng Việt; mỗi ý
ghi `[n]`; không suy đoán/số hiệu/ngày tháng; không có đáp án → đúng một dòng `KHÔNG_TÌM_THẤY`.

User: `NGỮ CẢNH` gồm `[n] (<tài liệu> | <Chương/Điều> | tr.<a>-<b>)\n<nội dung chunk>`, tuỳ chọn
`LỊCH SỬ HỘI THOẠI` (tối đa 6 lượt gần nhất qua `answer/history.py`) rồi `CÂU HỎI: <câu hỏi>`. Ngữ
cảnh cắt theo `RAGCORE_MAX_CONTEXT_CHARS` (6000). Khi có `history`, `rewrite_query()` viết lại câu
hỏi nối tiếp thành truy vấn độc lập trước khi `retrieve()` (fail-open nếu LLM lỗi; single-turn không
gọi thêm LLM).

## 3. Hai lớp từ chối

- Trước LLM: không có hit → `no_hits`; top dense < `answer_min_dense`, cờ `weak_match` (dense < 0.5)
  hoặc `score_rerank` < `answer_min_rerank` → `weak_match`; đều không gọi LLM. Khi reranker bật,
  ngưỡng dense xét dense lớn nhất trong tập ứng viên (không xét dense của riêng top sau rerank).
- Gọi LLM: timeout/4xx/5xx → `llm_error`; text rỗng hoặc bắt đầu `KHÔNG_TÌM_THẤY` → `llm_empty`;
  không có `[n]` → `no_citation` (vẫn trả text); `[n]` ngoài 1..k → `bad_citation`.
- Số trong ngoặc > 50 (vd. năm `[2016]`) không tính citation. `refused=True` → `citations` rỗng.
- `llm.chat` retry tối đa `RAGCORE_LLM_MAX_RETRIES` (mặc định 2) cho 408/429/5xx/lỗi mạng, backoff
  mũ; timeout và lỗi 4xx khác raise ngay. `RAGCORE_LLM_TIMEOUT` mặc định 120s (câu pháp lý dài đặt
  300); `RAGCORE_LLM_MAX_TOKENS` rỗng = không giới hạn, đặt số để chặn sinh dài.

## 4. Streaming

`answer_stream()` yield `{"type":"citations"}` → `{"type":"delta","text":...}` (có thể có
`{"type":"error","message":...}` nếu LLM lỗi) → `{"type":"done",...}`. Marker `KHÔNG_TÌM_THẤY` đệm
14 ký tự đầu để không lộ UI (bắt đầu bằng marker → không phát delta). Stream chỉ retry khi chưa phát
delta nào.

## 5. Hạn chế & kiểm chứng

- Reranker là tuỳ chọn (mặc định tắt); citation chỉ kiểm tra `[n]` hình thức; model nhỏ có thể trả
  thiếu ý. Xem số đo answer/abstain trong [eval.md](eval.md).
- Test: `uv run pytest src/rag-core/tests/test_llm.py src/rag-core/tests/test_rag.py -q`
  (MockTransport, không cần Ollama); thử thật: `uv run rag-core --ask "..." --stream`.
