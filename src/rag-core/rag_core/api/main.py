"""Entrypoint FastAPI cho rag-core.

Chạy: rag-core-api  hoặc  uvicorn rag_core.api.main:app --port 8001
Chi tiết endpoint: docs/rag-core/api.md
"""

from rag_core.api import create_app

app = create_app()


def run() -> None:
    """Console script rag-core-api."""
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8001, access_log=False)
