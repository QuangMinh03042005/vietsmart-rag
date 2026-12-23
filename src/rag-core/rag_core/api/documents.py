"""Route quản lý tài liệu: upload, list, get, chunks, delete."""

import hashlib
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, Request, Response, UploadFile

from rag_core.api import schemas
from rag_core.api.deps import document_out, service_of
from rag_core.errors import DocumentError
from rag_core.readers.registry import SUPPORTED_SUFFIXES

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/documents", tags=["documents"])


@router.post("", response_model=None)
def upload_document(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    title: str | None = Query(default=None, max_length=300),
    background: bool | None = Query(default=None),
) -> dict[str, Any]:
    service = service_of(request)
    data = file.file.read()
    limit = service.settings.max_upload_mb * 1024 * 1024
    if len(data) > limit:
        logger.info("upload reject reason=413 size=%d", len(data))
        raise HTTPException(413, f"File vượt quá {service.settings.max_upload_mb} MB")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        logger.info("upload reject reason=415 name=%s", file.filename)
        raise HTTPException(415, "Chỉ hỗ trợ PDF, DOCX, XLSX, PPTX, HTML, MD, CSV, TXT, EML")
    if suffix == ".pdf" and not data.startswith(b"%PDF"):
        logger.info("upload reject reason=415 name=%s", file.filename)
        raise HTTPException(415, "File không phải PDF hợp lệ")
    if suffix in {".docx", ".xlsx", ".pptx"} and not data.startswith(b"PK"):
        logger.info("upload reject reason=415 name=%s", file.filename)
        raise HTTPException(415, "File không phải DOCX/XLSX/PPTX hợp lệ")
    sha256 = hashlib.sha256(data).hexdigest()
    target = service.settings.pdf_dir / f"{sha256}{suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    doc_title = title or Path(file.filename or "tai-lieu").stem
    run_background = service.settings.background_ingest if background is None else background
    if run_background:
        job = service.start_ingest(target, title=doc_title)
        logger.info(
            "upload background name=%s sha=%s job=%s", file.filename, sha256[:8], job.id[:8]
        )
        response.status_code = 202
        return {"job": {"id": job.id, "status": job.status}}
    try:
        result = service.ingest(target, title=doc_title)
    except DocumentError as exc:
        target.unlink(missing_ok=True)  # không để lại file rác khi parse lỗi
        raise HTTPException(422, str(exc)) from exc
    row = service.store.get_document(result.document_id)
    if row is None:
        raise HTTPException(500, "Không đọc lại được tài liệu vừa ghi")
    logger.info(
        "upload done name=%s sha=%s deduped=%s chunks=%d kind=%s",
        file.filename,
        sha256[:8],
        result.deduped,
        result.chunk_count,
        row.kind,
    )
    response.status_code = 200 if result.deduped else 201
    return {"document": document_out(row), "deduped": result.deduped}


@router.get("", response_model=schemas.DocumentListOut)
def list_documents(
    request: Request,
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> schemas.DocumentListOut:
    rows = service_of(request).store.list_documents()
    page = rows[offset : offset + limit]
    return schemas.DocumentListOut(
        total=len(rows), items=[schemas.DocumentOut(**document_out(row)) for row in page]
    )


@router.get("/{document_id}", response_model=schemas.DocumentOut)
def get_document(request: Request, document_id: str) -> schemas.DocumentOut:
    row = service_of(request).store.get_document(document_id)
    if row is None:
        raise HTTPException(404, "Không tìm thấy tài liệu")
    return schemas.DocumentOut(**document_out(row))


@router.get("/{document_id}/chunks", response_model=schemas.ChunkListOut)
def list_chunks(
    request: Request,
    document_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> schemas.ChunkListOut:
    service = service_of(request)
    row = service.store.get_document(document_id)
    if row is None:
        raise HTTPException(404, "Không tìm thấy tài liệu")
    chunks = service.store.list_chunks(document_id, limit=limit, offset=offset)
    items = [
        schemas.ChunkOut(
            ordinal=chunk.ordinal,
            text=chunk.text,
            section_path=chunk.section_path,
            page_from=chunk.page_from,
            page_to=chunk.page_to,
            char_count=len(chunk.text),
            verified=chunk.verified,
            confidence=chunk.confidence,
            tags=list(chunk.tags),
        )
        for chunk in chunks
    ]
    return schemas.ChunkListOut(total=row.chunk_count, items=items)


@router.get("/{document_id}/pages", response_model=schemas.PageListOut)
def list_pages(request: Request, document_id: str) -> schemas.PageListOut:
    service = service_of(request)
    row = service.store.get_document(document_id)
    if row is None:
        raise HTTPException(404, "Không tìm thấy tài liệu")
    pages = service.store.list_pages(document_id)
    items = [
        schemas.PageOut(
            page_no=page.page_no,
            source=page.source,
            chars=page.chars,
            confidence=page.confidence,
        )
        for page in pages
    ]
    return schemas.PageListOut(total=len(pages), items=items)


@router.delete("/{document_id}", status_code=204)
def delete_document(request: Request, document_id: str) -> Response:
    if not service_of(request).delete(document_id):
        raise HTTPException(404, "Không tìm thấy tài liệu")
    return Response(status_code=204)
