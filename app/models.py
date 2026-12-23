"""Domain models shared across ingestion, retrieval, graph and agents."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PageText(BaseModel):
    page_number: int  # 1-based
    text: str


class DocumentMetadata(BaseModel):
    doc_id: str
    doc_name: str  # original file name
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    page_count: int = 0
    year: int | None = None
    sha256: str = ""


class Chunk(BaseModel):
    """A retrievable unit of text. Never crosses a page boundary."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    chunk_index: int
    text: str


class RetrievedChunk(BaseModel):
    """A chunk returned by a retriever, with the score of the stage that produced it."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    text: str
    score: float
    method: str  # dense | bm25 | hybrid | rerank
    scores: dict[str, float] = Field(default_factory=dict)  # per-stage scores for transparency

    @classmethod
    def from_chunk(cls, chunk: Chunk, score: float, method: str) -> "RetrievedChunk":
        return cls(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            doc_name=chunk.doc_name,
            page_number=chunk.page_number,
            text=chunk.text,
            score=float(score),
            method=method,
            scores={method: float(score)},
        )


class GraphFact(BaseModel):
    """A (subject)-[relation]->(object) triple with provenance from the knowledge graph."""

    subject: str
    subject_type: str
    relation: str
    object: str
    object_type: str
    doc_id: str | None = None
    doc_name: str | None = None
    page_number: int | None = None
    evidence: str | None = None

    def as_text(self) -> str:
        return f"({self.subject}:{self.subject_type}) -[{self.relation}]-> ({self.object}:{self.object_type})"


class ToolCallLog(BaseModel):
    """One actual tool invocation performed by an agent."""

    node: str
    tool: str
    arguments: dict[str, Any]
    reason: str = ""
    selected_by: str = "llm"  # llm | fallback
    n_results: int = 0
    latency_ms: float = 0.0
    error: str | None = None
