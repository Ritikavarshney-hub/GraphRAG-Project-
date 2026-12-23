"""RetrievalService: one object exposing every retrieval mode with timing information."""

from __future__ import annotations

import time
from typing import Literal

from app.ingestion.store import DocumentStore
from app.models import RetrievedChunk
from app.retrieval.dense import dense_search
from app.retrieval.embeddings import Embedder
from app.retrieval.hybrid import hybrid_search
from app.retrieval.reranker import Reranker, rerank_documents
from app.retrieval.sparse import BM25Manager, bm25_search
from app.retrieval.vector_store import QdrantStore

Mode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class RetrievalService:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: QdrantStore,
        doc_store: DocumentStore,
        reranker: Reranker | None,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.doc_store = doc_store
        self.reranker = reranker
        self.bm25 = BM25Manager(doc_store)
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.last_latency_ms: float = 0.0

    def dense(self, query: str, top_k: int = 5, doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        return dense_search(query, self.embedder, self.vector_store, top_k=top_k, doc_ids=doc_ids)

    def sparse(self, query: str, top_k: int = 5, doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        return bm25_search(query, self.bm25.index(), top_k=top_k, doc_ids=doc_ids)

    def hybrid(
        self, query: str, top_k: int = 5, rerank: bool = True, doc_ids: list[str] | None = None
    ) -> list[RetrievedChunk]:
        return hybrid_search(
            query,
            self.embedder,
            self.vector_store,
            self.bm25.index(),
            top_k=top_k,
            candidate_k=self.candidate_k,
            rrf_k=self.rrf_k,
            reranker=self.reranker if rerank else None,
            doc_ids=doc_ids,
        )

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        if self.reranker is None:
            return chunks[:top_k]
        return rerank_documents(query, chunks, self.reranker, top_k=top_k)

    def search(self, query: str, mode: Mode = "hybrid_rerank", top_k: int = 5) -> list[RetrievedChunk]:
        """Dispatch by mode and record latency in ``last_latency_ms``."""
        t0 = time.perf_counter()
        if mode == "dense":
            res = self.dense(query, top_k)
        elif mode == "bm25":
            res = self.sparse(query, top_k)
        elif mode == "hybrid":
            res = self.hybrid(query, top_k, rerank=False)
        elif mode == "hybrid_rerank":
            res = self.hybrid(query, top_k, rerank=True)
        else:
            raise ValueError(f"unknown retrieval mode: {mode}")
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return res
