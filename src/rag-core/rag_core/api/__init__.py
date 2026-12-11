"""Tạo FastAPI app: lifespan, auth, include router."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from rag_core import __version__
from rag_core.api import chat, documents, health, jobs, search
from rag_core.config import Settings, get_settings
from rag_core.service import Service

logger = logging.getLogger(__name__)

PUBLIC_PATHS = {"/health", "/docs", "/redoc", "/openapi.json"}


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        service = Service(resolved)
        application.state.service = service
        logger.info("rag-core sẵn sàng: %d chunk", len(service.snapshot().chunks))
        try:
            yield
        finally:
            service.close()

    application = FastAPI(
        title="rag-core",
        version=__version__,
        description="Tra cứu tài liệu PDF text tiếng Việt: hybrid search + trả lời có trích dẫn.",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def require_api_key(request: Request, call_next: Any) -> Any:
        needs_key = resolved.api_key and request.url.path not in PUBLIC_PATHS
        if needs_key and request.headers.get("x-api-key") != resolved.api_key:
            return JSONResponse({"detail": "API key không hợp lệ"}, status_code=401)
        return await call_next(request)

    application.include_router(health.router)
    application.include_router(documents.router)
    application.include_router(search.router)
    application.include_router(jobs.router)
    application.include_router(chat.router)
    return application
