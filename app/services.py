"""Dependency container: builds and caches every service once per process.

Optional infrastructure (Neo4j, LLM) never silently degrades into a fake: if it is not
available, the corresponding attribute is ``None`` and ``status()`` reports the reason.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from app.config.settings import Settings, get_settings
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.store import DocumentStore
from app.knowledge_graph.extractor import GraphExtractor
from app.knowledge_graph.graph_builder import GraphBuilder
from app.knowledge_graph.graph_queries import GraphQueries
from app.knowledge_graph.neo4j_client import GraphUnavailableError, Neo4jClient
from app.llm.base import LLMClient
from app.llm.factory import build_llm
from app.logging_config import get_logger, setup_logging
from app.models import Chunk, DocumentMetadata
from app.retrieval.embeddings import Embedder
from app.retrieval.reranker import Reranker
from app.retrieval.service import RetrievalService
from app.retrieval.vector_store import QdrantStore

log = get_logger(__name__)


@dataclass
class Services:
    settings: Settings
    embedder: Embedder
    vector_store: QdrantStore
    doc_store: DocumentStore
    retrieval: RetrievalService
    pipeline: IngestionPipeline
    llm: LLMClient | None = None
    llm_error: str | None = None
    neo4j: Neo4jClient | None = None
    graph_builder: GraphBuilder | None = None
    graph: GraphQueries | None = None
    graph_error: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # ------------------------------------------------------------ optional services
    def connect_graph(self) -> bool:
        s = self.settings
        try:
            self.neo4j = Neo4jClient(s.neo4j_uri, s.neo4j_user, s.neo4j_password.get_secret_value(), s.neo4j_database)
            self.graph_builder = GraphBuilder(self.neo4j)
            self.graph = GraphQueries(self.neo4j)
            self.graph_error = None
            return True
        except GraphUnavailableError as exc:
            self.neo4j = self.graph_builder = self.graph = None
            self.graph_error = str(exc)
            log.warning("knowledge graph unavailable", extra={"error": self.graph_error})
            return False

    def require_llm(self) -> LLMClient:
        if self.llm is None:
            raise RuntimeError(f"LLM unavailable: {self.llm_error}")
        return self.llm

    def require_graph(self) -> GraphQueries:
        if self.graph is None and not self.connect_graph():
            raise RuntimeError(f"Knowledge graph unavailable: {self.graph_error}")
        assert self.graph is not None
        return self.graph

    # ------------------------------------------------------------ graph construction
    def build_graph_for(self, meta: DocumentMetadata, chunks: list[Chunk]) -> dict[str, Any]:
        """Graph hook for the ingestion pipeline: LLM extraction -> validation -> Neo4j."""
        llm = self.require_llm()
        self.require_graph()
        assert self.graph_builder is not None
        with self._lock:  # serialise resolution against existing entities
            extractor = GraphExtractor(llm, self.settings.kg_max_extraction_calls_per_doc)
            result = extractor.extract_document(meta, chunks, known_entities=self.graph_builder.known_entities())
            counts = self.graph_builder.write(result, meta.doc_id, meta.doc_name, meta.year)
        return {**counts, "llm_calls": result.llm_calls}

    def build_graph_for_doc_id(self, doc_id: str) -> dict[str, Any]:
        rec = self.doc_store.get_document(doc_id)
        if rec is None:
            raise KeyError(doc_id)
        meta = DocumentMetadata.model_validate(rec)
        try:
            detail = self.build_graph_for(meta, self.doc_store.chunks_for(doc_id))
            self.doc_store.update_document(doc_id, graph_status="built")
            return detail
        except Exception:
            self.doc_store.update_document(doc_id, graph_status="failed")
            raise

    def doc_names(self) -> dict[str, str]:
        return {d["doc_id"]: d["doc_name"] for d in self.doc_store.list_documents()}

    def status(self) -> dict[str, Any]:
        s = self.settings
        llm_ok = False
        if self.llm is not None:
            llm_ok = self.llm.health() if hasattr(self.llm, "health") else True
        return {
            "vector_store": {"ok": True, "mode": self.vector_store.mode, "points": self.vector_store.count()},
            "documents": len(self.doc_store.list_documents()),
            "embedding_model": s.embedding_model,
            "reranker_model": s.reranker_model,
            "llm": {
                "ok": llm_ok,
                "provider": s.resolved_llm_provider,
                "model": s.llm_model_name,
                "error": self.llm_error or (None if llm_ok else "model endpoint not reachable / model not pulled"),
            },
            "graph": {"ok": self.neo4j is not None and self.neo4j.health(), "uri": s.neo4j_uri, "error": self.graph_error},
        }


_services: Services | None = None
_init_lock = threading.Lock()


def build_services(settings: Settings | None = None, connect_graph: bool = True) -> Services:
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    embedder = Embedder(settings.embedding_model, settings.device, settings.embedding_query_prefix)
    vstore = QdrantStore(
        settings.qdrant_collection,
        embedder.dimension,
        url=settings.qdrant_url or None,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        path=settings.qdrant_path,
    )
    dstore = DocumentStore(settings.index_dir)
    reranker = Reranker(settings.reranker_model, settings.device)
    retrieval = RetrievalService(embedder, vstore, dstore, reranker, settings.candidate_k, settings.rrf_k)
    pipeline = IngestionPipeline(
        dstore, vstore, embedder, settings.upload_dir, settings.chunk_size_words, settings.chunk_overlap_words,
        settings.max_upload_mb,
    )
    svc = Services(settings, embedder, vstore, dstore, retrieval, pipeline)
    try:
        svc.llm = build_llm(settings)
    except Exception as exc:
        svc.llm_error = str(exc)
        log.warning("llm unavailable", extra={"error": svc.llm_error})
    if connect_graph:
        svc.connect_graph()
    return svc


def get_services() -> Services:
    global _services
    if _services is None:
        with _init_lock:
            if _services is None:
                _services = build_services()
    return _services
