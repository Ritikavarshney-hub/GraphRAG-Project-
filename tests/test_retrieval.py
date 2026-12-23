from __future__ import annotations

from app.models import RetrievedChunk
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.sparse import BM25Index, tokenize
from app.models import Chunk


def _rc(cid: str, score: float = 1.0, method: str = "dense") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid, doc_id="d", doc_name="d.pdf", page_number=1, text=cid, score=score, method=method,
        scores={method: score},
    )


def test_tokenize_keeps_numbers_and_hyphens():
    assert tokenize("The BERT-base model got 28.4 BLEU") == ["bert-base", "model", "got", "28.4", "bleu"]


def test_rrf_math():
    a = [_rc("x"), _rc("y"), _rc("z")]
    b = [_rc("y", method="bm25"), _rc("w", method="bm25")]
    fused = reciprocal_rank_fusion([a, b], k=60)
    ids = [c.chunk_id for c in fused]
    assert ids[0] == "y"  # appears high in both lists
    y = fused[0]
    assert abs(y.score - (1 / 62 + 1 / 61)) < 1e-12
    assert set(y.scores) >= {"dense", "bm25", "rrf"}
    assert set(ids) == {"x", "y", "z", "w"}


def test_bm25_ranks_exact_term_match_first():
    chunks = [
        Chunk(chunk_id=f"c{i}", doc_id="d", doc_name="d.pdf", page_number=i + 1, chunk_index=0, text=t)
        for i, t in enumerate(["cats and dogs", "transformer self-attention heads", "graph neural network"])
    ]
    res = BM25Index(chunks).search("attention heads", top_k=2)
    assert res[0].chunk_id == "c1" and res[0].page_number == 2
    assert len(res) == 1  # zero-score chunks are excluded


def test_all_modes_return_correct_page(tmp_stack, sample_pdf_bytes):
    pipeline, retrieval, _ = tmp_stack
    pipeline.ingest_bytes(sample_pdf_bytes, "paper.pdf")
    q = "BLEU score WMT 2014 English-to-German"
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):  # reranker=None -> hybrid passthrough
        res = retrieval.search(q, mode=mode, top_k=3)
        assert res, mode
        assert res[0].page_number == 2, (mode, res[0])
        assert res[0].doc_name == "paper.pdf"


def test_doc_filter(tmp_stack, sample_pdf_bytes):
    pipeline, retrieval, _ = tmp_stack
    r = pipeline.ingest_bytes(sample_pdf_bytes, "paper.pdf")
    assert retrieval.dense("transformer", doc_ids=["nonexistent"]) == []
    assert retrieval.dense("transformer", doc_ids=[r.doc_id])
