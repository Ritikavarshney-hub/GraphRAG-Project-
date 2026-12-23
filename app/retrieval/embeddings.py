"""Sentence-Transformers embedding wrapper (CPU friendly, lazily loaded)."""

from __future__ import annotations

import os
import threading

import numpy as np

from app.logging_config import get_logger

log = get_logger(__name__)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class Embedder:
    """Wraps a SentenceTransformer model; vectors are L2-normalised (cosine == dot)."""

    def __init__(self, model_name: str, device: str = "cpu", query_prefix: str = "") -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.device = device
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    log.info("loading embedding model", extra={"model": self.model_name})
                    self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dimension(self) -> int:
        m = self.model
        getter = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
        dim = getter()
        assert dim is not None
        return int(dim)

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([self.query_prefix + text])[0]
