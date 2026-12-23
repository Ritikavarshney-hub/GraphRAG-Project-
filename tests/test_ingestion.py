from __future__ import annotations

import pytest

from app.ingestion.chunker import chunk_pages, chunk_text
from app.ingestion.metadata import compute_doc_id, extract_metadata
from app.ingestion.pdf_loader import PDFValidationError, clean_text, load_pdf_pages, validate_pdf_bytes
from app.models import PageText


def test_validate_rejects_non_pdf():
    with pytest.raises(PDFValidationError):
        validate_pdf_bytes(b"hello world", "x.pdf")
    with pytest.raises(PDFValidationError):
        validate_pdf_bytes(b"%PDF-1.4 ...", "x.txt")
    with pytest.raises(PDFValidationError):
        validate_pdf_bytes(b"", "x.pdf")


def test_validate_rejects_oversize(sample_pdf_bytes):
    with pytest.raises(PDFValidationError, match="limit"):
        validate_pdf_bytes(sample_pdf_bytes, "x.pdf", max_mb=0)


def test_validate_accepts_real_pdf(sample_pdf_bytes):
    validate_pdf_bytes(sample_pdf_bytes, "paper.pdf")


def test_load_pages_preserves_page_numbers(sample_pdf_bytes):
    pages = load_pdf_pages(sample_pdf_bytes)
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert "GraphSage" in pages[0].text
    assert "28.4" in pages[1].text


def test_clean_text_joins_hyphenation():
    assert clean_text("repre-\nsentation learn\ning") == "representation learn ing"


def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} has five words." for i in range(40))
    chunks = chunk_text(text, chunk_size=30, overlap=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 30 for c in chunks)
    # overlap: the last sentence of chunk i starts chunk i+1
    assert chunks[0].split(".")[-2].strip() in chunks[1]


def test_chunk_text_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=10, overlap=10)


def test_chunk_pages_never_cross_pages():
    pages = [PageText(page_number=1, text="alpha " * 100), PageText(page_number=2, text="beta " * 100)]
    chunks = chunk_pages(pages, "d1", "doc.pdf", chunk_size=30, overlap=5)
    for c in chunks:
        assert ("alpha" in c.text) != ("beta" in c.text)
        assert c.chunk_id.startswith(f"d1:p{c.page_number}:")


def test_metadata_and_content_id(sample_pdf_bytes):
    meta = extract_metadata(sample_pdf_bytes, "some/dir/paper.pdf")
    assert meta.doc_name == "paper.pdf"
    assert meta.page_count == 3
    assert meta.title and "Test Paper" in meta.title
    assert meta.doc_id == compute_doc_id(sample_pdf_bytes)[0]


def test_pipeline_ingests_and_dedupes(tmp_stack, sample_pdf_bytes):
    pipeline, _, dstore = tmp_stack
    r1 = pipeline.ingest_bytes(sample_pdf_bytes, "paper.pdf")
    assert r1.status == "indexed" and r1.n_chunks >= 3
    r2 = pipeline.ingest_bytes(sample_pdf_bytes, "copy_of_paper.pdf")
    assert r2.status == "duplicate" and r2.doc_id == r1.doc_id
    assert len(dstore.list_documents()) == 1
    assert pipeline.vector_store.count() == r1.n_chunks
    # every chunk carries the full provenance
    for c in dstore.all_chunks():
        assert c.doc_id == r1.doc_id and c.doc_name == "paper.pdf" and c.page_number in (1, 2, 3)


def test_pipeline_graph_hook_failure_is_isolated(tmp_stack, sample_pdf_bytes):
    pipeline, _, _ = tmp_stack

    def broken_hook(meta, chunks):
        raise RuntimeError("neo4j down")

    r = pipeline.ingest_bytes(sample_pdf_bytes, "paper.pdf", graph_hook=broken_hook)
    assert r.status == "indexed" and r.graph_status == "failed"


def test_pipeline_delete(tmp_stack, sample_pdf_bytes):
    pipeline, _, dstore = tmp_stack
    r = pipeline.ingest_bytes(sample_pdf_bytes, "paper.pdf")
    pipeline.delete(r.doc_id)
    assert dstore.list_documents() == [] and pipeline.vector_store.count() == 0
