"""Pydantic request/response schemas for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    components: dict[str, Any]


class DocumentInfo(BaseModel):
    doc_id: str
    doc_name: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    page_count: int = 0
    year: int | None = None
    n_chunks: int = 0
    graph_status: str = "unknown"


class UploadResponse(BaseModel):
    doc_id: str
    doc_name: str
    title: str | None
    status: str
    n_pages: int
    n_chunks: int
    seconds: float
    graph_status: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: Literal["basic", "hybrid", "graphrag", "agentic"] = "agentic"


class Citation(BaseModel):
    id: str
    kind: str
    doc_id: str | None = None
    doc_name: str | None = None
    page_number: int | None = None
    chunk_id: str | None = None
    text: str = ""


class QueryResponse(BaseModel):
    question: str
    mode: str
    answer: str
    abstained: bool
    citations: list[Citation]
    passages: list[dict[str, Any]]
    facts: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    plan: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    trace: list[str]
    errors: list[str] = Field(default_factory=list)
    usage: dict[str, Any]
    latency_ms: float
    retrieval_latency_ms: float | None = None
    llm: dict[str, str]


class RetrieveResponse(BaseModel):
    query: str
    mode: str
    latency_ms: float
    results: list[dict[str, Any]]


class GraphResponse(BaseModel):
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    stats: dict[str, Any]


class EvaluateRequest(BaseModel):
    modes: list[Literal["basic", "hybrid", "graphrag", "agentic"]] = ["basic", "hybrid", "graphrag", "agentic"]
    retrieval_only: bool = False
    judge: bool = True
    limit: int | None = Field(default=None, ge=1, le=500)


class EvaluateResponse(BaseModel):
    job_id: str
    status: str
    detail: dict[str, Any] = Field(default_factory=dict)
