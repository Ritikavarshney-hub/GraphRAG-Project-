"""PDF validation and per-page text extraction with PyMuPDF."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pymupdf as fitz

from app.models import PageText


class PDFValidationError(ValueError):
    """Raised when an uploaded file is not an acceptable PDF."""


def validate_pdf_bytes(data: bytes, filename: str, max_mb: int = 50) -> None:
    """Validate an uploaded PDF before it touches disk or the index.

    Checks extension, size, magic header, parseability, encryption and text content.
    """
    if not filename.lower().endswith(".pdf"):
        raise PDFValidationError(f"'{filename}' is not a .pdf file")
    if not data:
        raise PDFValidationError("File is empty")
    if len(data) > max_mb * 1024 * 1024:
        raise PDFValidationError(f"File exceeds {max_mb} MB limit ({len(data) / 1e6:.1f} MB)")
    if not data[:1024].lstrip().startswith(b"%PDF"):
        raise PDFValidationError("Missing %PDF header; file is not a valid PDF")
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise PDFValidationError("Encrypted / password-protected PDFs are not supported")
            if doc.page_count == 0:
                raise PDFValidationError("PDF has no pages")
            if not any(page.get_text("text").strip() for page in doc):
                raise PDFValidationError(
                    "PDF contains no extractable text (scanned PDFs need OCR, which is not supported)"
                )
    except PDFValidationError:
        raise
    except Exception as exc:  # PyMuPDF raises various exception types on corrupt input
        raise PDFValidationError(f"Could not parse PDF: {exc}") from exc


_HYPHEN_BREAK = re.compile(r"(\b\w+)-\n(\w)")


def _join_hyphen(m: re.Match) -> str:
    # "repre-\nsentation" -> "representation", but keep compounds like "English-\nto" -> "English-to"
    left = m.group(1)
    return f"{left}{m.group(2)}" if left.islower() else f"{left}-{m.group(2)}"
_MULTI_NL = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t\u00a0]+")
_ARXIV_STAMP = re.compile(r"^arXiv:\d{4}\.\d{4,5}v\d+\s+\[[^\]]+\]\s+\d+\s+\w+\s+\d{4}$", re.M)


def clean_text(text: str) -> str:
    """Normalise whitespace, rejoin hyphenated line breaks, drop arXiv side stamps."""
    text = unicodedata.normalize("NFKC", text).replace("\r", "")  # NFKC: "ﬁ" -> "fi"
    text = _ARXIV_STAMP.sub("", text)
    text = _HYPHEN_BREAK.sub(_join_hyphen, text)
    # Join single newlines inside paragraphs, keep paragraph breaks.
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = _SPACES.sub(" ", text)
    text = _MULTI_NL.sub("\n\n", text)
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n")
    return text.strip()


def load_pdf_pages(source: Path | bytes) -> list[PageText]:
    """Extract cleaned text for each page. Page numbers are 1-based physical pages."""
    doc = fitz.open(source) if isinstance(source, Path) else fitz.open(stream=source, filetype="pdf")
    with doc:
        pages: list[PageText] = []
        for i, page in enumerate(doc):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append(PageText(page_number=i + 1, text=text))
    return pages
