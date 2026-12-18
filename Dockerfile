# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Tách tầng manifest để tận dụng Docker cache khi chỉ sửa code
COPY pyproject.toml uv.lock ./
COPY src/rag-core/pyproject.toml src/rag-core/pyproject.toml
RUN uv sync --frozen --no-dev --no-install-workspace

COPY src/rag-core/rag_core src/rag-core/rag_core
RUN uv sync --frozen --no-dev --no-editable


FROM python:3.12-slim-bookworm AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    RAGCORE_DATA_DIR=/data/rag-core \
    RAGCORE_LOG_FILE=/data/rag-core/logs/rag-core.log \
    RAGCORE_LLM_BASE_URL=http://host.docker.internal:11434/v1 \
    HF_HOME=/cache/huggingface

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home appuser \
    && mkdir -p /data/rag-core /cache/huggingface \
    && chown -R appuser:appgroup /data/rag-core /cache/huggingface

WORKDIR /app
COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv

USER appuser
EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3)"

CMD ["uvicorn", "rag_core.api.main:app", "--host", "0.0.0.0", "--port", "8001", "--no-access-log"]
