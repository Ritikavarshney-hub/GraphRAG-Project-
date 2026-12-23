"""Orchestration tests for the LangGraph agent using a scripted LLM test double.

These verify routing / tool execution / verification logic deterministically. Real-LLM behaviour
is exercised by tests/test_e2e_live.py and the benchmark.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.agents.synthesizer import ABSTAIN_TOKEN
from app.agents.tools import ToolRegistry
from app.agents.workflow import AgentWorkflow
from app.models import GraphFact
from tests.fakes import ScriptedLLM, tool_response


class FakeGraph:
    """TEST DOUBLE for GraphQueries."""

    def entity_search(self, q, limit=5, entity_type=None):
        return [{"key": "rag", "name": "RAG", "type": "Model"}]

    def relationship_search(self, entity, relation=None, direction="both", limit=25):
        return [GraphFact(subject="RAG", subject_type="Model", relation="USES", object="DPR", object_type="Model",
                          doc_id="d", page_number=3, evidence="based on DPR")]

    def multi_hop(self, source, target=None, max_hops=3, limit=15):
        return [self.relationship_search(source)]


@pytest.fixture
def agent_env(tmp_stack, sample_pdf_bytes):
    pipeline, retrieval, dstore = tmp_stack
    pipeline.ingest_bytes(sample_pdf_bytes, "paper.pdf")

    def make(handler, graph=False, max_steps=12, max_retries=1):
        svc = SimpleNamespace(retrieval=retrieval, graph=FakeGraph() if graph else None, graph_error=None if graph else "off",
                              doc_names=lambda: {d["doc_id"]: d["doc_name"] for d in dstore.list_documents()})
        llm = ScriptedLLM(handler)
        return AgentWorkflow(llm, ToolRegistry(svc), max_steps=max_steps, max_retries=max_retries), llm

    return make


def plan(complexity="simple", needs_graph=False, **kw):
    return {"complexity": complexity, "question_type": "single_hop" if complexity == "simple" else "multi_hop",
            "needs_graph": needs_graph, "sub_questions": kw.get("subs", []), "key_entities": kw.get("ents", []), "reasoning": "t"}


def test_simple_path_skips_graph_and_cites_pages(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return plan()
        if purpose == "retrieval_tool_selection":
            assert {t.name for t in tools} == {"vector_search", "bm25_search", "hybrid_search"}
            return tool_response(("bm25_search", {"query": "BLEU WMT 2014", "reason": "exact metric"}))
        if purpose == "synthesis":
            return "The model reached 28.4 BLEU [1]."
        if purpose == "verification":
            return {"claims": [{"id": 1, "supported": True}]}
        raise AssertionError(purpose)

    wf, llm = agent_env(h, graph=True)
    out = wf.run("What BLEU score was reached?")
    assert out["trace"] == ["planner", "retrieve", "synthesize", "verify", "finalize"]
    assert "graph_reason" not in out["trace"]
    assert out["tool_calls"][0]["tool"] == "bm25_search" and out["tool_calls"][0]["selected_by"] == "llm"
    assert out["tool_calls"][0]["reason"] == "exact metric"
    assert out["citations"][0]["page_number"] == 2 and out["citations"][0]["doc_name"] == "paper.pdf"
    assert not out["abstained"]
    assert out["usage"]["llm_calls"] == 4


def test_complex_path_uses_graph_tools(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return plan("complex", True, subs=["What retriever does RAG use?", "What generator?"], ents=["RAG"])
        if purpose == "retrieval_tool_selection":
            return tool_response(("hybrid_search", {"query": "RAG retriever"}), ("vector_search", {"query": "RAG generator"}))
        if purpose == "graph_tool_selection":
            assert all(t.name.startswith("graph_") for t in tools)
            return tool_response(("graph_relationship_search", {"entity": "RAG", "relation": "USES"}))
        if purpose == "synthesis":
            assert "[G1] RAG -USES-> DPR" in prompt
            return "RAG uses DPR as its retriever [G1]. The generator is BART [1]."
        if purpose == "verification":
            return {"claims": [{"id": 1, "supported": True}, {"id": 2, "supported": True}]}
        raise AssertionError(purpose)

    wf, _ = agent_env(h, graph=True)
    out = wf.run("How does RAG combine its retriever and generator?")
    assert "graph_reason" in out["trace"]
    tools = [t["tool"] for t in out["tool_calls"]]
    assert tools == ["hybrid_search", "vector_search", "graph_relationship_search"]
    assert any(c["kind"] == "graph" and c["page_number"] == 3 for c in out["citations"])


def test_graph_requested_but_unavailable_is_skipped(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        return {"planner": plan("complex", True), "synthesis": "Answer [1].", "verification": {"claims": [{"id": 1, "supported": True}]}}.get(
            purpose, tool_response(("hybrid_search", {"query": "x transformer"})))

    wf, _ = agent_env(h, graph=False)
    out = wf.run("Complex relation question?")
    assert "graph_reason" not in out["trace"]
    assert "Neo4j unavailable" in out["plan"]["reasoning"]


def test_verifier_triggers_retry_then_accepts(agent_env):
    state = {"synth": 0}

    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return plan()
        if purpose == "retrieval_tool_selection":
            if "RETRY" in prompt:
                return tool_response(("bm25_search", {"query": "DPR BART retriever generator"}))
            return tool_response(("vector_search", {"query": "graph neural"}))
        if purpose == "synthesis":
            state["synth"] += 1
            return "RAG uses the moon [1]." if state["synth"] == 1 else "The retriever is DPR [1]."
        if purpose == "verification":
            return {"claims": [{"id": 1, "supported": state["synth"] > 1}]}
        raise AssertionError(purpose)

    wf, _ = agent_env(h)
    out = wf.run("Which retriever does RAG use?")
    assert out["trace"].count("retrieve") == 2 and out["retries"] == 1
    assert out["answer"] == "The retriever is DPR [1]." and not out["abstained"]
    assert len(out["queries_tried"]) == 2


def test_unanswerable_abstains_after_retry(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return plan()
        if purpose == "retrieval_tool_selection":
            return tool_response(("hybrid_search", {"query": "GPT-4 MMLU"}))
        if purpose == "synthesis":
            return f"{ABSTAIN_TOKEN}: the passages do not mention GPT-4."
        raise AssertionError(purpose)

    wf, _ = agent_env(h)
    out = wf.run("What does GPT-4 score on MMLU?")
    assert out["abstained"] and out["citations"] == []
    assert out["retries"] == 1 and out["trace"][-1] == "finalize"
    assert "could not find enough evidence" in out["answer"]


def test_unsupported_claims_are_removed(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return plan()
        if purpose == "retrieval_tool_selection":
            return tool_response(("hybrid_search", {"query": "BLEU"}))
        if purpose == "synthesis":
            return "It reached 28.4 BLEU [1]. It was trained on Mars [1]. It has eight heads [1]."
        if purpose == "verification":
            return {"claims": [{"id": 1, "supported": True}, {"id": 2, "supported": False}, {"id": 3, "supported": True}]}
        raise AssertionError(purpose)

    wf, _ = agent_env(h, max_retries=0)
    out = wf.run("BLEU?")
    assert "Mars" not in out["answer"] and "28.4" in out["answer"]
    assert out["verification"]["decision"] == "accept_with_removals"


def test_fallback_when_llm_emits_no_tool_call(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return plan()
        if purpose == "retrieval_tool_selection":
            return "I would search for it."  # no function call
        if purpose == "synthesis":
            return "Answer [1]."
        return {"claims": [{"id": 1, "supported": True}]}

    wf, _ = agent_env(h)
    out = wf.run("transformer self-attention heads?")
    assert out["tool_calls"][0]["selected_by"] == "fallback" and out["tool_calls"][0]["tool"] == "hybrid_search"


def test_planner_bad_json_uses_labelled_heuristic(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        if purpose.startswith("planner"):
            return "garbage"
        if purpose == "retrieval_tool_selection":
            return tool_response(("hybrid_search", {"query": "x"}))
        if purpose == "synthesis":
            return "A [1]."
        return {"claims": [{"id": 1, "supported": True}]}

    wf, _ = agent_env(h)
    out = wf.run("Compare BERT and RoBERTa")
    assert out["plan"]["source"] == "fallback" and out["plan"]["complexity"] == "complex"


def test_max_steps_guard(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return plan()
        return tool_response(("hybrid_search", {"query": "x"}))

    wf, _ = agent_env(h, max_steps=2)
    out = wf.run("anything")
    assert out["trace"] == ["planner", "retrieve", "finalize"]


def test_tool_registry_validates_arguments(agent_env):
    wf, _ = agent_env(lambda *a: {})
    res = wf.tools.execute("vector_search", {"query": ""}, node="t")
    assert res.log.error and "non-empty" in res.log.error
    res = wf.tools.execute("drop_database", {}, node="t")
    assert "unknown tool" in res.log.error
    res = wf.tools.execute("graph_entity_search", {"name": "BERT"}, node="t")
    assert "unavailable" in res.log.error
    res = wf.tools.execute("bm25_search", {"query": "BLEU", "top_k": 999}, node="t")
    assert res.log.error is None and res.log.arguments["top_k"] == 999 and len(res.passages) <= 8


def test_plan_coverage_searches_every_sub_question(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return plan("complex", False, subs=["BLEU score?", "graph neural networks?", "RAG generator?"])
        if purpose == "retrieval_tool_selection":
            return tool_response(("bm25_search", {"query": "BLEU"}))  # LLM covers only the first one
        if purpose == "synthesis":
            return "A [1]."
        return {"claims": [{"id": 1, "supported": True}]}

    wf, _ = agent_env(h)
    out = wf.run("three part question")
    by = [(t["tool"], t["selected_by"]) for t in out["tool_calls"]]
    assert by == [("bm25_search", "llm"), ("hybrid_search", "plan_coverage"), ("hybrid_search", "plan_coverage")]


def test_verifier_attributes_supported_uncited_claim(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return plan()
        if purpose == "retrieval_tool_selection":
            return tool_response(("bm25_search", {"query": "BLEU WMT"}))
        if purpose == "synthesis":
            return "The model reached 28.4 BLEU."  # correct but uncited
        if purpose == "verification":
            assert "[1]" in prompt  # uncited claim is checked against all evidence
            return {"claims": [{"id": 1, "supported": True, "evidence_ids": ["1", "99"]}]}
        raise AssertionError(purpose)

    wf, _ = agent_env(h)
    out = wf.run("What BLEU score?")
    assert out["answer"] == "The model reached 28.4 BLEU [1]."
    assert out["citations"][0]["page_number"] == 2
    assert out["verification"]["attributions"]


def test_router_backstop_upgrades_complex_cues(agent_env):
    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return plan("simple", False)  # LLM under-classifies
        if purpose == "retrieval_tool_selection":
            return tool_response(("hybrid_search", {"query": "x"}))
        if purpose == "graph_tool_selection":
            return tool_response(("graph_relationship_search", {"entity": "RAG"}))
        if purpose == "synthesis":
            return "A [1]."
        return {"claims": [{"id": 1, "supported": True}]}

    wf, _ = agent_env(h, graph=True)
    out = wf.run("Compare the retriever and the generator of RAG")
    assert out["plan"]["complexity"] == "complex" and "router" in out["plan"]["reasoning"]
    assert "graph_reason" in out["trace"]
    out2 = wf.run("How many heads are there?")
    assert out2["plan"]["complexity"] == "simple" and "graph_reason" not in out2["trace"]
