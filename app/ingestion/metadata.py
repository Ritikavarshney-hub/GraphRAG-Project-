"""Document metadata extraction (title, authors, year) from PDF metadata and layout."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf as fitz

from app.models import DocumentMetadata

_YEAR = re.compile(r"\b(19[89]\d|20[0-4]\d)\b")
_ARXIV_ID = re.compile(r"arXiv:(\d{2})(\d{2})\.\d{4,5}")


def compute_doc_id(data: bytes) -> tuple[str, str]:
    """Content-addressed id: identical bytes -> identical doc id (deduplication)."""
    digest = hashlib.sha256(data).hexdigest()
    return digest[:16], digest


def _title_from_layout(page: fitz.Page) -> str | None:
    """Pick the text set in the largest font on the first page (usual title heuristic)."""
    spans: list[tuple[float, str]] = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = span.get("text", "").strip()
                if len(txt) > 2 and not txt.lower().startswith("arxiv"):
                    spans.append((round(span.get("size", 0), 1), txt))
    if not spans:
        return None
    max_size = max(size for size, _ in spans)
    title = " ".join(t for size, t in spans if size == max_size)
    title = re.sub(r"\s+", " ", title).strip()
    return title[:300] or None


def _authors_from_meta(raw: str | None) -> list[str]:
    if not raw:
        return []
    parts = re.split(r";|,| and ", raw)
    return [p.strip() for p in parts if 2 < len(p.strip()) < 80]


def extract_metadata(data: bytes, doc_name: str) -> DocumentMetadata:
    """Build `DocumentMetadata` from the PDF bytes."""
    doc_id, sha = compute_doc_id(data)
    with fitz.open(stream=data, filetype="pdf") as doc:
        meta = doc.metadata or {}
        title = (meta.get("title") or "").strip()
        first_page_text = doc[0].get_text("text") if doc.page_count else ""
        if not title or len(title) < 5 or title.lower().endswith((".pdf", ".dvi", ".tex")):
            title = _title_from_layout(doc[0]) if doc.page_count else None
        authors = _authors_from_meta(meta.get("author"))
        year: int | None = None
        if m := _ARXIV_ID.search(first_page_text):
            year = 2000 + int(m.group(1))
        elif m := re.search(r"D:(\d{4})", meta.get("creationDate") or ""):
            year = int(m.group(1))
        elif m := _YEAR.search(first_page_text):
            year = int(m.group(1))
        return DocumentMetadata(
            doc_id=doc_id,
            doc_name=Path(doc_name).name,
            title=title or Path(doc_name).stem,
            authors=authors,
            page_count=doc.page_count,
            year=year,
            sha256=sha,
        )
