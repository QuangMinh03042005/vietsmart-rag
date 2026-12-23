# Docker — đóng gói & chạy `rag-core`

## 1. Chạy nhanh (Ollama trên máy host)

Mặc định `docker-compose.yml` kết nối Ollama chạy trên máy host qua `host.docker.internal:11434` (có
`host-gateway` cho Linux), dùng thẳng DB ở `data/rag-core/` và cache model `bge-m3` trong named
volume `hf-cache`.

```powershell
docker compose up -d --build
Invoke-RestMethod http://127.0.0.1:8001/health   # Swagger: http://127.0.0.1:8001/docs
```

## 2. Chạy kèm container Ollama & Chunk Tagger

- Profile `ollama` (máy chưa cài Ollama):

```powershell
$env:DOCKER_LLM_BASE_URL = "http://ollama:11434/v1"
docker compose --profile ollama up -d --build
docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M
```

- Profile `tagger` (kết nối `vietsmart-chunk-tagger`, mặc định thư mục anh em
  `../vietsmart-chunk-tagger`; chi tiết [tagger.md](tagger.md)):

```powershell
$env:DOCKER_TAGGER_URL = "http://tagger-api:8002"
docker compose --profile tagger up -d --build
```

## 3. Volumes, cấu hình & CLI

| Mount / Volume                   | Vai trò                                                |
| -------------------------------- | ------------------------------------------------------ |
| `./data/rag-core:/data/rag-core` | Lưu `rag.db`, `embeddings.npz`, `pdfs/`, `logs/`       |
| `hf-cache:/cache/huggingface`    | Giữ model `BAAI/bge-m3` (~2.3 GB) giữa các lần rebuild |
| `ollama-models:/root/.ollama`    | Lưu weights LLM khi bật `--profile ollama`             |

- File `.env` (nếu có) được nạp tự động qua `env_file`; các biến `RAGCORE_DATA_DIR`, `HF_HOME` và
  `RAGCORE_LLM_BASE_URL` (qua `DOCKER_LLM_BASE_URL`) được Compose đặt riêng để không bị giá trị
  local (`localhost:11434`) ghi đè. Đổi cổng host bằng `RAGCORE_PORT`.
- Chạy CLI trong container: `docker compose exec rag-core rag-core --version`.
- Container chạy dưới user non-root (`uid 10001`). Trên Linux, nếu `./data/rag-core` thuộc UID khác,
  cấp quyền `sudo chown -R 10001:10001 data/rag-core`.

## 4. Thiết kế image & giới hạn

- **Multi-stage** (`uv:python3.12-bookworm-slim` → `python:3.12-slim-bookworm`), cài
  `torch==2.15.0+cpu` trên Linux (`pytorch-cpu` index trong `pyproject.toml`) để không kéo bộ thư
  viện NVIDIA CUDA (~4 GB).
- **Chưa đóng gói**: extra `ocr` (Surya + `llama-server` binary) — giữ mặc định
  `RAGCORE_OCR_ENGINE=none`.
- Kiểm tra cú pháp Compose: `docker compose config --quiet`.
