"""Dense (embedding) retrieval over Qdrant."""

from __future__ import annotations

from app.models import RetrievedChunk
from app.retrieval.embeddings import Embedder
from app.retrieval.vector_store import QdrantStore


def dense_search(
    query: str,
    embedder: Embedder,
    store: QdrantStore,
    top_k: int = 5,
    doc_ids: list[str] | None = None,
) -> list[RetrievedChunk]:
    """Embed the query and return the ``top_k`` most cosine-similar chunks."""
    if not query.strip():
        return []
    return store.search(embedder.embed_query(query), top_k=top_k, doc_ids=doc_ids)
