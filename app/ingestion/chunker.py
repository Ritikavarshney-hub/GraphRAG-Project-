"""Sentence-aware, page-preserving chunking with configurable size and overlap."""

from __future__ import annotations

import re

from app.models import Chunk, PageText

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if para:
            sentences.extend(s.strip() for s in _SENTENCE_SPLIT.split(para) if s.strip())
    return sentences


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack sentences into chunks of ~``chunk_size`` words.

    Consecutive chunks share roughly ``overlap`` words (whole sentences are carried over).
    Sentences longer than ``chunk_size`` are hard-split by words.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    units: list[list[str]] = []
    for sent in split_sentences(text):
        words = sent.split()
        for i in range(0, len(words), chunk_size):
            units.append(words[i : i + chunk_size])

    chunks: list[str] = []
    current: list[list[str]] = []
    count = 0
    for unit in units:
        if current and count + len(unit) > chunk_size:
            chunks.append(" ".join(w for u in current for w in u))
            # carry trailing sentences as overlap
            carry: list[list[str]] = []
            carried = 0
            for prev in reversed(current):
                if carried + len(prev) > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev)
            current, count = carry, carried
        current.append(unit)
        count += len(unit)
    if current:
        tail = " ".join(w for u in current for w in u)
        # avoid emitting a chunk that is only the overlap of the previous one
        if not chunks or not chunks[-1].endswith(tail):
            chunks.append(tail)
    return chunks


def chunk_pages(
    pages: list[PageText],
    doc_id: str,
    doc_name: str,
    chunk_size: int = 180,
    overlap: int = 40,
    min_words: int = 8,
) -> list[Chunk]:
    """Chunk every page independently so each chunk maps to exactly one page."""
    out: list[Chunk] = []
    for page in pages:
        for idx, text in enumerate(chunk_text(page.text, chunk_size, overlap)):
            if len(text.split()) < min_words:
                continue
            out.append(
                Chunk(
                    chunk_id=f"{doc_id}:p{page.page_number}:c{idx}",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page_number=page.page_number,
                    chunk_index=idx,
                    text=text,
                )
            )
    return out
