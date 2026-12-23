"""Sparse keyword retrieval with BM25 (rank-bm25 Okapi)."""

from __future__ import annotations

import re
import threading

from rank_bm25 import BM25Okapi

from app.models import Chunk, RetrievedChunk

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
STOPWORDS = frozenset(
    """a an and are as at be by for from has have how in is it its of on or that the this to was were
    what when where which who whom why with does did do which their they them than then there these
    those into about can could should would also our we you your i me my not no""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens (keeps e.g. 'bert-base', '28.4'), stopwords removed."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """In-memory BM25 index over all chunks. Rebuilt when the chunk store changes."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None

    def search(self, query: str, top_k: int = 5, doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        if self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: list[RetrievedChunk] = []
        for i in order:
            if scores[i] <= 0:
                break
            c = self.chunks[i]
            if doc_ids and c.doc_id not in doc_ids:
                continue
            out.append(RetrievedChunk.from_chunk(c, float(scores[i]), "bm25"))
            if len(out) >= top_k:
                break
        return out


class BM25Manager:
    """Caches a BM25Index and rebuilds it lazily when the store revision changes."""

    def __init__(self, store) -> None:
        self.store = store
        self._index: BM25Index | None = None
        self._revision = -1
        self._lock = threading.Lock()

    def index(self) -> BM25Index:
        with self._lock:
            if self._index is None or self._revision != self.store.revision:
                self._index = BM25Index(self.store.all_chunks())
                self._revision = self.store.revision
            return self._index


def bm25_search(
    query: str, index: BM25Index, top_k: int = 5, doc_ids: list[str] | None = None
) -> list[RetrievedChunk]:
    """Return the ``top_k`` chunks with highest BM25 score (zero-score chunks excluded)."""
    return index.search(query, top_k=top_k, doc_ids=doc_ids)
