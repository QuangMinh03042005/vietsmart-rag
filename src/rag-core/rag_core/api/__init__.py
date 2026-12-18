"""Tạo FastAPI app: lifespan, auth, include router."""

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from rag_core import __version__
from rag_core.api import chat, documents, health, jobs, search, ui
from rag_core.api.service import Service
from rag_core.config import Settings, get_settings
from rag_core.logging import request_id_var, setup_logging

logger = logging.getLogger(__name__)

PUBLIC_PATHS = {"/", "/health", "/docs", "/redoc", "/openapi.json"}


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        setup_logging(resolved.log_level, json_mode=resolved.log_json, log_file=resolved.log_file)
        service = Service(resolved)
        application.state.service = service
        stats = service.stats
        logger.info(
            "rag-core ready docs=%d chunks=%d ocr=%s llm=%s db=%s",
            stats.documents,
            stats.chunks,
            resolved.ocr_engine,
            resolved.llm_model,
            resolved.db_path,
        )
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
        path = request.url.path
        is_public = path in PUBLIC_PATHS or path.startswith("/static/")
        needs_key = resolved.api_key and not is_public
        if needs_key and request.headers.get("x-api-key") != resolved.api_key:
            return JSONResponse({"detail": "API key không hợp lệ"}, status_code=401)
        return await call_next(request)

    @application.middleware("http")
    async def request_logging(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("http 500 %s %s", request.method, request.url.path)
            logger.info(
                "http %s %s 500 %.1fms",
                request.method,
                request.url.path,
                (time.perf_counter() - started) * 1000,
            )
            request_id_var.reset(token)
            raise
        elapsed = (time.perf_counter() - started) * 1000
        logger.info(
            "http %s %s %s %.1fms", request.method, request.url.path, response.status_code, elapsed
        )
        request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response

    application.mount("/static", StaticFiles(directory=ui.STATIC_DIR), name="static")
    application.include_router(ui.router)
    application.include_router(health.router)
    application.include_router(documents.router)
    application.include_router(search.router)
    application.include_router(jobs.router)
    application.include_router(chat.router)
    return application
