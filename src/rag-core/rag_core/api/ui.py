"""Phục vụ Web UI tĩnh tại GET / và thư mục static/."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

STATIC_DIR = Path(__file__).resolve().parent / "static"

router = APIRouter(include_in_schema=False)


@router.get("/")
def index() -> FileResponse:
    """Trả trang Web UI tra cứu và hỏi đáp."""
    return FileResponse(STATIC_DIR / "index.html")
