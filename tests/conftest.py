"""Shared fixtures.

Test doubles used here are explicitly named (``HashingEmbedder``) and used only in
unit tests; integration tests (marked ``integration``) use the real models/services.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pymupdf as fitz
import numpy as np
import pytest
from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ingestion.pipeline import IngestionPipeline  # noqa: E402
from app.ingestion.store import DocumentStore  # noqa: E402
from app.retrieval.service import RetrievalService  # noqa: E402
from app.retrieval.vector_store import QdrantStore  # noqa: E402


class HashingEmbedder:
    """TEST DOUBLE: deterministic bag-of-words hashing embedder (no model download)."""

    model_name = "test-hashing-embedder"
    dimension = 256

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                tok = "".join(ch for ch in tok if ch.isalnum())
                if tok:
                    h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                    out[i, h % self.dimension] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def make_pdf(pages: list[str], title: str = "Test Paper") -> bytes:
    doc = fitz.open()
    for i, body in enumerate(pages):
        page = doc.new_page()
        y = 72
        if i == 0:
            page.insert_text((72, y), title, fontsize=20)
            y += 40
        rect = fitz.Rect(72, y, 540, 760)
        page.insert_textbox(rect, body, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


SAMPLE_PAGES = [
    "Graph neural networks propagate information along edges. We propose GraphSage, a method for "
    "inductive representation learning on large graphs. It is evaluated on the Reddit dataset.",
    "The transformer architecture relies on self-attention. Multi-head attention uses eight heads. "
    "BLEU score on WMT 2014 English-to-German reached 28.4 points.",
    "Retrieval augmented generation combines a dense retriever with a seq2seq generator. "
    "The retriever is DPR and the generator is BART.",
]


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    return make_pdf(SAMPLE_PAGES)


@pytest.fixture
def tmp_stack(tmp_path):
    """A fully wired ingestion + retrieval stack on in-memory Qdrant and a hashing embedder."""
    embedder = HashingEmbedder()
    vstore = QdrantStore("test", embedder.dimension, client=QdrantClient(":memory:"))
    dstore = DocumentStore(tmp_path / "index")
    pipeline = IngestionPipeline(dstore, vstore, embedder, tmp_path / "uploads", chunk_size=40, overlap=10)
    retrieval = RetrievalService(embedder, vstore, dstore, reranker=None, candidate_k=10)
    return pipeline, retrieval, dstore
