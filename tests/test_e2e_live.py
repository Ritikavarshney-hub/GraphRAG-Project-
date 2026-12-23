"""Live end-to-end tests against the real stack (Qdrant, Neo4j, LLM, indexed sample papers).

Skipped automatically when the infrastructure / corpus is not available.
Run:  pytest -m integration tests/test_e2e_live.py
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def engine():
    try:
        from app.agents.pipelines import QueryEngine
        from app.services import build_services

        svc = build_services()
    except Exception as exc:
        pytest.skip(f"infrastructure unavailable: {exc}")
    if svc.llm is None or not getattr(svc.llm, "health", lambda: True)():
        pytest.skip("LLM unavailable")
    names = {d["doc_name"] for d in svc.doc_store.list_documents()}
    if "attention_is_all_you_need.pdf" not in names:
        pytest.skip("sample corpus not indexed (run scripts/ingest_samples.py)")
    return QueryEngine(svc)


@pytest.mark.parametrize("mode", ["basic", "hybrid", "graphrag", "agentic"])
def test_single_hop_answer_with_page_citation(engine, mode):
    out = engine.answer("How many attention heads does the Transformer use in multi-head attention?", mode)
    assert not out["abstained"], out["answer"]
    assert "8" in out["answer"] or "eight" in out["answer"].lower()
    pages = {(c["doc_name"], c["page_number"]) for c in out["citations"]}
    assert ("attention_is_all_you_need.pdf", 5) in pages or any(p["page_number"] == 5 for p in out["passages"])


def test_agent_invokes_tools_and_logs_them(engine):
    out = engine.answer("RAG's retriever is initialized from which pre-trained model, and what encoders does that model use?", "agentic")
    assert out["tool_calls"], "agent executed no tools"
    assert out["trace"][0] == "planner" and out["trace"][-1] == "finalize"
    assert out["usage"]["llm_calls"] >= 3


def test_unanswerable_is_not_invented(engine):
    out = engine.answer("What accuracy does GPT-4 achieve on the MMLU benchmark according to these papers?", "agentic")
    assert out["abstained"] or "not" in out["answer"].lower(), out["answer"]
