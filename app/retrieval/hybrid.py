"""Hybrid retrieval: dense + BM25 fused with Reciprocal Rank Fusion, optional reranking."""

from __future__ import annotations

from app.models import RetrievedChunk
from app.retrieval.dense import dense_search
from app.retrieval.embeddings import Embedder
from app.retrieval.reranker import Reranker, rerank_documents
from app.retrieval.sparse import BM25Index, bm25_search
from app.retrieval.vector_store import QdrantStore


def reciprocal_rank_fusion(result_lists: list[list[RetrievedChunk]], k: int = 60) -> list[RetrievedChunk]:
    """RRF (Cormack et al., 2009): score(d) = sum_i 1 / (k + rank_i(d)), rank starting at 1.

    Only ranks are used, so dense cosine scores and BM25 scores need no calibration.
    """
    fused: dict[str, float] = {}
    best: dict[str, RetrievedChunk] = {}
    stage_scores: dict[str, dict[str, float]] = {}
    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            best.setdefault(chunk.chunk_id, chunk)
            stage_scores.setdefault(chunk.chunk_id, {}).update(chunk.scores)
    ordered = sorted(fused, key=lambda cid: fused[cid], reverse=True)
    return [
        best[cid].model_copy(
            update={"score": fused[cid], "method": "hybrid", "scores": {**stage_scores[cid], "rrf": fused[cid]}}
        )
        for cid in ordered
    ]


def hybrid_search(
    query: str,
    embedder: Embedder,
    store: QdrantStore,
    bm25: BM25Index,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    reranker: Reranker | None = None,
    doc_ids: list[str] | None = None,
) -> list[RetrievedChunk]:
    """Dense top-``candidate_k`` + BM25 top-``candidate_k`` -> RRF -> (rerank) -> top-``top_k``."""
    dense = dense_search(query, embedder, store, top_k=candidate_k, doc_ids=doc_ids)
    sparse = bm25_search(query, bm25, top_k=candidate_k, doc_ids=doc_ids)
    fused = reciprocal_rank_fusion([dense, sparse], k=rrf_k)
    if reranker is not None:
        return rerank_documents(query, fused[:candidate_k], reranker, top_k=top_k)
    return fused[:top_k]
