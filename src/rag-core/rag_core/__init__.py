"""RAG core: tiền xử lý PDF text, chunking và embedding cho tiếng Việt."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("rag-core")
except PackageNotFoundError:  # chạy trực tiếp từ source chưa cài package
    __version__ = "0.0.0"
