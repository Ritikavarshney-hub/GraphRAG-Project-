"""LangGraph workflow: planner -> retrieve -> [graph_reason] -> synthesize -> verify -> (retry | finalize).

Conditional routing:
  * simple questions skip graph reasoning (lightweight path)
  * complex questions use graph reasoning only if the planner asks for it and Neo4j is available
  * the verifier may send the run back to retrieval (bounded by ``max_retries``)
  * a global ``max_steps`` guard forces finalisation
"""

from __future__ import annotations

import time
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.graph_agent import graph_node
from app.agents.planner import planner_node
from app.agents.retrieval_agent import retrieval_node
from app.agents.state import AgentState
from app.agents.synthesizer import build_citations, synthesize_node
from app.agents.tools import ToolRegistry
from app.agents.verifier import finalize_answer, verify_node
from app.llm.base import LLMClient, track_usage
from app.logging_config import get_logger
from app.models import GraphFact, RetrievedChunk

log = get_logger(__name__)


class AgentWorkflow:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        max_steps: int = 12,
        max_retries: int = 1,
        unsupported_threshold: float = 0.34,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.threshold = unsupported_threshold
        self.graph = self._build()

    # ------------------------------------------------------------ graph definition
    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("planner", lambda s: planner_node(s, self.llm, self.tools.graph_available))
        g.add_node("retrieve", lambda s: retrieval_node(s, self.llm, self.tools))
        g.add_node("graph_reason", lambda s: graph_node(s, self.llm, self.tools))
        g.add_node("synthesize", lambda s: synthesize_node(s, self.llm))
        g.add_node("verify", lambda s: verify_node(s, self.llm, self.max_retries, self.threshold))
        g.add_node("finalize", self._finalize)

        g.add_edge(START, "planner")
        g.add_conditional_edges("planner", self._guard(lambda s: "retrieve"), ["retrieve", "finalize"])
        g.add_conditional_edges("retrieve", self._guard(self._after_retrieve), ["graph_reason", "synthesize", "finalize"])
        g.add_conditional_edges("graph_reason", self._guard(lambda s: "synthesize"), ["synthesize", "finalize"])
        g.add_conditional_edges("synthesize", self._guard(lambda s: "verify"), ["verify", "finalize"])
        g.add_conditional_edges("verify", self._guard(self._after_verify), ["retrieve", "finalize"])
        g.add_edge("finalize", END)
        return g.compile()

    def _guard(self, route):
        def wrapped(state: AgentState) -> str:
            if state.get("steps", 0) >= self.max_steps:
                log.warning("max steps reached; finalising", extra={"steps": state.get("steps")})
                return "finalize"
            return route(state)

        return wrapped

    @staticmethod
    def _after_retrieve(state: AgentState) -> str:
        plan = state.get("plan") or {}
        if plan.get("needs_graph") and plan.get("complexity") == "complex" and not state.get("graph_done"):
            return "graph_reason"
        return "synthesize"

    @staticmethod
    def _after_verify(state: AgentState) -> str:
        return "retrieve" if (state.get("verification") or {}).get("decision") == "retry" else "finalize"

    @staticmethod
    def _finalize(state: AgentState) -> dict:
        answer, abstained = finalize_answer(state)
        passages = [RetrievedChunk.model_validate(p) for p in state.get("passages", [])]
        facts = [GraphFact.model_validate(f) for f in state.get("facts", [])]
        return {
            "answer": answer,
            "abstained": abstained,
            "citations": [] if abstained else build_citations(answer, passages, facts),
            "trace": state.get("trace", []) + ["finalize"],
        }

    # ------------------------------------------------------------ execution
    def run(self, question: str) -> dict[str, Any]:
        """Run the agent; returns final state plus usage and latency."""
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        init: AgentState = {
            "question": question.strip(), "steps": 0, "retries": 0, "trace": [], "errors": [],
            "tool_calls": [], "passages": [], "facts": [], "queries_tried": [], "graph_done": False,
        }
        t0 = time.perf_counter()
        with track_usage() as usage:
            final = self.graph.invoke(init, {"recursion_limit": self.max_steps * 2 + 5})
        final = dict(final)
        final["usage"] = usage.as_dict()
        final["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        final["retrieval_latency_ms"] = round(
            sum(t["latency_ms"] for t in final.get("tool_calls", []) if t["tool"] in ("vector_search", "bm25_search", "hybrid_search")), 1
        )
        return final

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()
