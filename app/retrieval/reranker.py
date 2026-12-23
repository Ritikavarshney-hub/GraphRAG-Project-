"""Cross-encoder reranking (sentence-transformers CrossEncoder)."""

from __future__ import annotations

import threading

from app.logging_config import get_logger
from app.models import RetrievedChunk

log = get_logger(__name__)


class Reranker:
    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    log.info("loading reranker", extra={"model": self.model_name})
                    self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.predict([(query, t) for t in texts], show_progress_bar=False)]


def rerank_documents(
    query: str, chunks: list[RetrievedChunk], reranker: Reranker, top_k: int = 5
) -> list[RetrievedChunk]:
    """Re-score (query, passage) pairs with a cross-encoder and keep the best ``top_k``.

    Earlier-stage scores are preserved in ``scores`` for transparency.
    """
    if not chunks:
        return []
    scores = reranker.score(query, [c.text for c in chunks])
    out = []
    for c, s in zip(chunks, scores):
        out.append(c.model_copy(update={"score": s, "method": "rerank", "scores": {**c.scores, "rerank": s}}))
    out.sort(key=lambda c: c.score, reverse=True)
    return out[:top_k]
