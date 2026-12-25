"""Pydantic model cho HTTP API. Chi tiết: docs/rag-core/api.md"""

from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    sha256: str
    filename: str
    title: str
    page_count: int
    char_count: int
    chunk_count: int
    pipeline_version: str
    embedding_model: str
    embedding_dim: int
    status: str
    kind: str = "pdf_text"
    ocr_engine: str | None = None
    scan_pages: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class DocumentListOut(BaseModel):
    total: int
    items: list[DocumentOut]


class UploadOut(BaseModel):
    document: DocumentOut
    deduped: bool


class ChunkOut(BaseModel):
    ordinal: int
    text: str
    section_path: str
    page_from: int
    page_to: int
    char_count: int
    verified: bool = True
    confidence: float = 1.0
    tags: list[str] = Field(default_factory=list)


class PageOut(BaseModel):
    page_no: int
    source: str
    chars: int
    confidence: float | None = None


class PageListOut(BaseModel):
    total: int
    items: list[PageOut]


class ChunkListOut(BaseModel):
    total: int
    items: list[ChunkOut]


class HistoryTurnIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=50)
    tags: list[str] = Field(default_factory=list, max_length=14)
    tag_mode: Literal["any", "all"] = "any"
    document_ids: list[str] = Field(default_factory=list, max_length=50)


class HitOut(BaseModel):
    rank: int
    score_fused: float
    score_dense: float
    score_bm25: float
    weak_match: bool
    score_rerank: float | None = None
    document: str
    document_id: str
    section_path: str
    page_from: int
    page_to: int
    snippet: str
    verified: bool = True
    tags: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    hits: list[HitOut]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    stream: bool = False
    tags: list[str] = Field(default_factory=list, max_length=14)
    tag_mode: Literal["any", "all"] = "any"
    document_ids: list[str] = Field(default_factory=list, max_length=50)
    history: list[HistoryTurnIn] = Field(default_factory=list, max_length=20)


class CitationOut(BaseModel):
    index: int
    document: str
    section_path: str
    page_from: int
    page_to: int
    snippet: str
    verified: bool = True
    tags: list[str] = Field(default_factory=list)


class TagCountOut(BaseModel):
    id: str
    group: str
    name_vi: str
    count: int


class TagsResponse(BaseModel):
    tags: list[TagCountOut]
    total_chunks: int
    tagged_chunks: int
    tagger_enabled: bool


class RetagResponse(BaseModel):
    total_chunks: int
    updated_chunks: int
    tagged_chunks: int
    elapsed_s: float


class ChatResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationOut]
    refused: bool
    reason: str | None
    rewritten_question: str | None = None


class StatsOut(BaseModel):
    documents: int
    chunks: int
    embedding_model: str
    embedding_dim: int
    db_bytes: int
    llm_model: str
    corpus_loaded: bool
    stale_documents: int


class JobOut(BaseModel):
    id: str
    status: str
    document_id: str | None = None
    error: str | None = None
