"""Query engine exposing the four benchmarked configurations behind one interface.

  basic    : dense retrieval -> answer                               (fixed pipeline, 1 LLM call)
  hybrid   : dense + BM25 -> RRF -> cross-encoder rerank -> answer   (fixed pipeline, 1 LLM call)
  graphrag : hybrid passages + graph facts from deterministic entity linking -> answer (fixed, 1 LLM call)
  agentic  : LangGraph agent (LLM planning, LLM tool selection, conditional graph use, verification, retry)
"""

from __future__ import annotations

import time
from typing import Any, Literal

from app.agents.synthesizer import build_citations, generate_answer
from app.agents.tools import ToolRegistry
from app.agents.workflow import AgentWorkflow
from app.llm.base import track_usage
from app.models import GraphFact, RetrievedChunk

QueryMode = Literal["basic", "hybrid", "graphrag", "agentic"]
MODES: tuple[str, ...] = ("basic", "hybrid", "graphrag", "agentic")


class QueryEngine:
    def __init__(self, services) -> None:
        self.svc = services
        s = services.settings
        self.top_k = s.top_k
        self.tools = ToolRegistry(services, default_top_k=s.top_k)
        self._agent: AgentWorkflow | None = None

    @property
    def agent(self) -> AgentWorkflow:
        if self._agent is None:
            s = self.svc.settings
            self._agent = AgentWorkflow(
                self.svc.require_llm(), self.tools, s.agent_max_steps, s.agent_max_retrieval_retries,
                s.agent_unsupported_threshold,
            )
        return self._agent

    def answer(self, question: str, mode: QueryMode = "agentic") -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "agentic":
            out = self.agent.run(question)
        else:
            out = self._fixed_pipeline(question, mode)
        out["mode"] = mode
        out["question"] = question
        out["llm"] = {"provider": self.svc.settings.resolved_llm_provider, "model": self.svc.settings.llm_model_name}
        return out

    # ------------------------------------------------------------ baselines
    def _fixed_pipeline(self, question: str, mode: str) -> dict[str, Any]:
        llm = self.svc.require_llm()
        logs: list[dict] = []
        errors: list[str] = []
        t0 = time.perf_counter()
        with track_usage() as usage:
            tool = "vector_search" if mode == "basic" else "hybrid_search"
            res = self.tools.execute(tool, {"query": question, "top_k": self.top_k, "reason": f"fixed {mode} pipeline"},
                                     node="retrieve", selected_by="pipeline")
            logs.append(res.log.model_dump())
            passages: list[RetrievedChunk] = res.passages
            retrieval_ms = res.log.latency_ms
            facts: list[GraphFact] = []
            if mode == "graphrag":
                facts, glogs, gerr = self._graph_evidence(question)
                logs.extend(glogs)
                errors.extend(gerr)
            try:
                answer, abstained = generate_answer(question, passages, facts, llm)
            except Exception as exc:
                errors.append(f"synthesis: {exc}")
                answer, abstained = "Answer generation failed.", True
        return {
            "answer": answer,
            "abstained": abstained,
            "citations": [] if abstained else build_citations(answer, passages, facts),
            "passages": [p.model_dump() for p in passages],
            "facts": [f.model_dump() for f in facts],
            "tool_calls": logs,
            "plan": None,
            "verification": None,
            "trace": ["retrieve"] + (["graph_lookup"] if mode == "graphrag" else []) + ["synthesize"],
            "errors": errors,
            "usage": usage.as_dict(),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "retrieval_latency_ms": retrieval_ms,
        }

    def _graph_evidence(self, question: str) -> tuple[list[GraphFact], list[dict], list[str]]:
        """Deterministic GraphRAG: link question entities to graph nodes, take 1-hop relations and
        the multi-hop path between the two best-linked entities."""
        if self.svc.graph is None:
            return [], [], [f"graph unavailable: {self.svc.graph_error}"]
        try:
            linked = self.svc.graph.link_entities(question, limit=3)
        except Exception as exc:
            return [], [], [f"entity linking: {exc}"]
        facts: list[GraphFact] = []
        logs: list[dict] = []
        for ent in linked:
            r = self.tools.execute("graph_relationship_search", {"entity": ent["name"], "reason": "linked entity"},
                                   node="graph_lookup", selected_by="pipeline")
            logs.append(r.log.model_dump())
            facts.extend(f for f in r.facts[:10] if f not in facts)
        if len(linked) >= 2:
            r = self.tools.execute("graph_multi_hop_search",
                                   {"source": linked[0]["name"], "target": linked[1]["name"], "max_hops": 3,
                                    "reason": "path between linked entities"},
                                   node="graph_lookup", selected_by="pipeline")
            logs.append(r.log.model_dump())
            facts.extend(f for f in r.facts if f not in facts)
        return facts[:20], logs, []
