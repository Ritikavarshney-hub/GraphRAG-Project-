"""Local document registry + chunk store (JSON on disk).

Qdrant holds vectors; this store is the canonical list of documents and chunk texts,
used for de-duplication, the BM25 corpus and document listing.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from app.models import Chunk, DocumentMetadata


class DocumentStore:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._docs_path = self.index_dir / "documents.json"
        self._chunks_path = self.index_dir / "chunks.jsonl"
        self._lock = threading.RLock()
        self._docs: dict[str, dict] = {}
        self._chunks: dict[str, Chunk] = {}
        self.revision = 0
        self._mtime = 0.0
        self._load()

    # ---------------- persistence ----------------
    def _stamp(self) -> float:
        return max((p.stat().st_mtime for p in (self._docs_path, self._chunks_path) if p.exists()), default=0.0)

    def _maybe_reload(self) -> None:
        """Pick up changes written by another process (e.g. scripts/ingest_samples.py while the API runs)."""
        if self._stamp() > self._mtime:
            with self._lock:
                self._docs, self._chunks = {}, {}
                self._load()
                self.revision += 1

    def _load(self) -> None:
        if self._docs_path.exists():
            self._docs = json.loads(self._docs_path.read_text(encoding="utf-8"))
        if self._chunks_path.exists():
            with self._chunks_path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        c = Chunk.model_validate_json(line)
                        self._chunks[c.chunk_id] = c
        self._mtime = self._stamp()

    def _flush(self) -> None:
        tmp = self._docs_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._docs, indent=2), encoding="utf-8")
        tmp.replace(self._docs_path)
        tmp = self._chunks_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for c in self._chunks.values():
                fh.write(c.model_dump_json() + "\n")
        tmp.replace(self._chunks_path)
        self._mtime = self._stamp()

    # ---------------- API ----------------
    def has_document(self, doc_id: str) -> bool:
        self._maybe_reload()
        return doc_id in self._docs

    def add_document(self, meta: DocumentMetadata, chunks: list[Chunk], extra: dict | None = None) -> None:
        with self._lock:
            record = meta.model_dump()
            record["n_chunks"] = len(chunks)
            record.update(extra or {})
            self._docs[meta.doc_id] = record
            for c in chunks:
                self._chunks[c.chunk_id] = c
            self.revision += 1
            self._flush()

    def update_document(self, doc_id: str, **fields) -> None:
        with self._lock:
            if doc_id in self._docs:
                self._docs[doc_id].update(fields)
                self._flush()

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self._docs.pop(doc_id, None)
            self._chunks = {k: v for k, v in self._chunks.items() if v.doc_id != doc_id}
            self.revision += 1
            self._flush()

    def get_document(self, doc_id: str) -> dict | None:
        self._maybe_reload()
        return self._docs.get(doc_id)

    def list_documents(self) -> list[dict]:
        self._maybe_reload()
        return list(self._docs.values())

    def all_chunks(self) -> list[Chunk]:
        self._maybe_reload()
        return list(self._chunks.values())

    def chunks_for(self, doc_id: str) -> list[Chunk]:
        self._maybe_reload()
        return [c for c in self._chunks.values() if c.doc_id == doc_id]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)
