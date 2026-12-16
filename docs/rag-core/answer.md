# rag.py + llm.py — trả lời có trích dẫn

## 1. Pipeline

```text
câu hỏi ─ retrieve: hybrid search top_k (index.py)
  ├─ không có hit / top dense < ngưỡng → TỪ CHỐI (không gọi LLM)
  └─ có căn cứ → build_context ([1]…[k] + tài liệu/Điều/trang)
      └─ llm.chat / llm.stream_chat (OpenAI-compatible)
          ├─ KHÔNG_TÌM_THẤY → TỪ CHỐI
          └─ Answer(text, citations, refused, reason) + kiểm tra [n]
```

## 2. Prompt

System: trợ lý tra cứu văn bản pháp quy Việt Nam; chỉ dùng NGỮ CẢNH; trả lời ngắn, tiếng Việt; mỗi ý
ghi `[n]`; không suy đoán/số hiệu/ngày tháng; không có đáp án → đúng một dòng `KHÔNG_TÌM_THẤY`.

User: `NGỮ CẢNH` gồm `[n] (<tài liệu> | <Chương/Điều> | tr.<a>-<b>)\n<nội dung chunk>` rồi
`CÂU HỎI: <câu hỏi>`. Ngữ cảnh cắt theo `RAGCORE_MAX_CONTEXT_CHARS` (6000).

## 3. Hai lớp từ chối

- Trước LLM: không có hit → `no_hits`; top dense < `answer_min_dense` hoặc `weak_match` (dense <
  0.5) → `weak_match`; đều không gọi LLM.
- Gọi LLM: timeout/4xx/5xx → `llm_error`; text rỗng hoặc bắt đầu `KHÔNG_TÌM_THẤY` → `llm_empty`;
  không có `[n]` → `no_citation` (vẫn trả text); `[n]` ngoài 1..k → `bad_citation`.
- Số trong ngoặc > 50 (vd. năm `[2016]`) không tính citation. `refused=True` → `citations` rỗng.

## 4. Streaming

`answer_stream()` yield `{"type":"citations"}` → `{"type":"delta","text":...}` →
`{"type":"done",...}`. Marker `KHÔNG_TÌM_THẤY` đệm 14 ký tự đầu để không lộ UI (bắt đầu bằng marker
→ không phát delta).

## 5. Hạn chế & kiểm chứng

- Một tầng retrieval (chưa reranker), 5 chunk; ngưỡng qua env `RAGCORE_ANSWER_MIN_DENSE` /
  `WEAK_MATCH_DENSE`. Không lịch sử hội thoại; citation chỉ kiểm tra `[n]` hình thức; chưa
  retry/backoff, câu pháp lý dài cần `RAGCORE_LLM_TIMEOUT=300`.
- Test: `uv run pytest src/rag-core/tests/test_llm.py src/rag-core/tests/test_rag.py -q`
  (MockTransport, không cần Ollama); thử thật: `uv run rag-core --ask "..." --stream`.
