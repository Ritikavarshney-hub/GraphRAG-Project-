"""Qdrant vector store (server mode via QDRANT_URL, or embedded local mode)."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from app.logging_config import get_logger
from app.models import Chunk, RetrievedChunk

log = get_logger(__name__)


class VectorStoreError(RuntimeError):
    pass


def point_id(chunk_id: str) -> str:
    """Deterministic UUID per chunk => re-upserting the same chunk is idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"graphmind:{chunk_id}"))


class QdrantStore:
    def __init__(
        self,
        collection: str,
        dimension: int,
        url: str | None = None,
        api_key: str | None = None,
        path: Path | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection = collection
        self.dimension = dimension
        try:
            if client is not None:
                self.client = client
                self.mode = "injected"
            elif url:
                self.client = QdrantClient(url=url, api_key=api_key, timeout=30)
                self.client.get_collections()  # fail fast if unreachable
                self.mode = f"server:{url}"
            else:
                assert path is not None
                Path(path).mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=str(path))
                self.mode = f"local:{path}"
        except Exception as exc:
            raise VectorStoreError(f"Cannot connect to Qdrant ({url or path}): {exc}") from exc
        self.ensure_collection()

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            log.info("creating qdrant collection", extra={"collection": self.collection})
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self.dimension, distance=models.Distance.COSINE),
            )
            if self.mode.startswith("server"):  # payload indexes only matter on a Qdrant server
                self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)

    def upsert_chunks(self, chunks: list[Chunk], vectors: np.ndarray, batch: int = 128) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        for i in range(0, len(chunks), batch):
            points = [
                models.PointStruct(id=point_id(c.chunk_id), vector=v.tolist(), payload=c.model_dump())
                for c, v in zip(chunks[i : i + batch], vectors[i : i + batch])
            ]
            self.client.upsert(self.collection, points=points, wait=True)

    def search(self, vector: np.ndarray, top_k: int, doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        flt = None
        if doc_ids:
            flt = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))])
        res = self.client.query_points(
            self.collection, query=vector.tolist(), limit=top_k, query_filter=flt, with_payload=True
        )
        return [
            RetrievedChunk.from_chunk(Chunk.model_validate(p.payload), p.score, "dense") for p in res.points
        ]

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])
            ),
        )

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count
