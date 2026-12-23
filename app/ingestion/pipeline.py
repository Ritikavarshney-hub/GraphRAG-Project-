"""End-to-end ingestion: validate -> extract -> clean -> chunk -> embed -> index (-> graph)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from pydantic import BaseModel

from app.ingestion.chunker import chunk_pages
from app.ingestion.metadata import extract_metadata
from app.ingestion.pdf_loader import load_pdf_pages, validate_pdf_bytes
from app.ingestion.store import DocumentStore
from app.logging_config import get_logger
from app.models import Chunk, DocumentMetadata
from app.retrieval.embeddings import Embedder
from app.retrieval.vector_store import QdrantStore

log = get_logger(__name__)


class IngestionResult(BaseModel):
    doc_id: str
    doc_name: str
    title: str | None
    status: str  # indexed | duplicate
    n_pages: int
    n_chunks: int
    seconds: float
    graph_status: str = "not_requested"
    graph_detail: dict | None = None


GraphHook = Callable[[DocumentMetadata, list[Chunk]], dict]


class IngestionPipeline:
    def __init__(
        self,
        doc_store: DocumentStore,
        vector_store: QdrantStore,
        embedder: Embedder,
        upload_dir: Path,
        chunk_size: int = 180,
        overlap: int = 40,
        max_upload_mb: int = 50,
    ) -> None:
        self.doc_store = doc_store
        self.vector_store = vector_store
        self.embedder = embedder
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.max_upload_mb = max_upload_mb

    def ingest_bytes(self, data: bytes, filename: str, graph_hook: GraphHook | None = None) -> IngestionResult:
        """Ingest one PDF. Identical content (sha256) is detected and not re-indexed."""
        t0 = time.perf_counter()
        validate_pdf_bytes(data, filename, self.max_upload_mb)
        meta = extract_metadata(data, filename)

        if self.doc_store.has_document(meta.doc_id):
            existing = self.doc_store.get_document(meta.doc_id) or {}
            log.info("duplicate document skipped", extra={"doc_id": meta.doc_id, "doc_name": filename})
            return IngestionResult(
                doc_id=meta.doc_id,
                doc_name=existing.get("doc_name", meta.doc_name),
                title=existing.get("title"),
                status="duplicate",
                n_pages=existing.get("page_count", meta.page_count),
                n_chunks=existing.get("n_chunks", 0),
                seconds=time.perf_counter() - t0,
                graph_status=existing.get("graph_status", "unknown"),
            )

        # Persist the original upload under its content id (never trust the client filename as a path).
        (self.upload_dir / f"{meta.doc_id}.pdf").write_bytes(data)

        pages = load_pdf_pages(data)
        chunks = chunk_pages(pages, meta.doc_id, meta.doc_name, self.chunk_size, self.overlap)
        if not chunks:
            raise ValueError("No chunks produced from document text")
        vectors = self.embedder.embed([c.text for c in chunks])
        self.vector_store.upsert_chunks(chunks, vectors)
        self.doc_store.add_document(meta, chunks, extra={"graph_status": "not_built"})
        log.info(
            "document indexed",
            extra={"doc_id": meta.doc_id, "pages": len(pages), "chunks": len(chunks)},
        )

        result = IngestionResult(
            doc_id=meta.doc_id,
            doc_name=meta.doc_name,
            title=meta.title,
            status="indexed",
            n_pages=meta.page_count,
            n_chunks=len(chunks),
            seconds=0.0,
        )
        if graph_hook is not None:
            try:
                detail = graph_hook(meta, chunks)
                result.graph_status, result.graph_detail = "built", detail
            except Exception as exc:  # graph is optional: vector index stays usable
                log.error("graph construction failed", extra={"doc_id": meta.doc_id, "error": str(exc)})
                result.graph_status, result.graph_detail = "failed", {"error": str(exc)}
            self.doc_store.update_document(meta.doc_id, graph_status=result.graph_status)
        result.seconds = time.perf_counter() - t0
        return result

    def ingest_path(self, path: Path, graph_hook: GraphHook | None = None) -> IngestionResult:
        return self.ingest_bytes(Path(path).read_bytes(), Path(path).name, graph_hook)

    def delete(self, doc_id: str) -> None:
        self.vector_store.delete_document(doc_id)
        self.doc_store.delete_document(doc_id)
        (self.upload_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
