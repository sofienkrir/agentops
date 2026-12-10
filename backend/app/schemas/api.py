"""Request and response models for the REST API (they also drive the Swagger docs)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app: str
    version: str
    demo_mode: bool
    provider: str
    embedding: str
    time: float


class DocumentOut(BaseModel):
    id: str
    filename: str
    status: Literal["queued", "processing", "ready", "failed"]
    error: str | None = None
    size_bytes: int
    page_count: int | None = None
    chunk_count: int | None = None
    word_count: int | None = None
    title: str | None = None
    author: str | None = None
    entity: str | None = None
    injection_flags: int = 0
    is_sample: bool = False
    embedding_id: str | None = None
    created_at: float
    processed_at: float | None = None
    duplicate: bool | None = None


class UploadError(BaseModel):
    filename: str
    code: str
    message: str


class UploadResponse(BaseModel):
    documents: list[DocumentOut]
    errors: list[UploadError]


class PageOut(BaseModel):
    document_id: str
    page_number: int
    page_count: int | None
    text: str
    chunks: list[dict[str, Any]]


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500, examples=["customer concentration risk"])
    top_k: int = Field(default=6, ge=1, le=20)
    document_ids: list[str] | None = None
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class SearchResult(BaseModel):
    rank: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float
    vector_score: float | None
    bm25_score: float | None
    injection_flag: bool


class SearchResponse(BaseModel):
    query: str
    mode: str
    embedding: str
    duration_ms: float
    results: list[SearchResult]


class ResearchRequest(BaseModel):
    task: str = Field(min_length=10, max_length=2000, examples=[
        "Identify the main financial risks in these reports, compare their figures and list "
        "any contradictions, with citations."])
    document_ids: list[str] = Field(min_length=1, max_length=20)
