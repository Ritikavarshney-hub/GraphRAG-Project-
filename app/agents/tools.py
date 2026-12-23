"""Agent tools: JSON-schema specs handed to the LLM + the Python functions that execute them.

The LLM chooses tools through native function calling; ``ToolRegistry.execute`` validates
the arguments and runs the real retrieval / graph code. Nothing is simulated.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from app.llm.base import ToolSpec
from app.logging_config import get_logger
from app.models import GraphFact, RetrievedChunk, ToolCallLog

log = get_logger(__name__)

_QUERY = {"type": "string", "description": "Search query (a focused question or keywords)."}
_TOPK = {"type": "integer", "description": "Number of passages to return (5-8).", "minimum": 5, "maximum": 8}
_REASON = {"type": "string", "description": "One short sentence: why this tool and query."}

RETRIEVAL_TOOL_SPECS = [
    ToolSpec(
        name="vector_search",
        description="Dense semantic search over paper passages. Best for paraphrased / conceptual questions.",
        parameters={"type": "object", "properties": {"query": _QUERY, "top_k": _TOPK, "reason": _REASON}, "required": ["query"]},
    ),
    ToolSpec(
        name="bm25_search",
        description="Keyword (BM25) search. Best for exact names, acronyms, numbers, dataset or metric names.",
        parameters={"type": "object", "properties": {"query": _QUERY, "top_k": _TOPK, "reason": _REASON}, "required": ["query"]},
    ),
    ToolSpec(
        name="hybrid_search",
        description="Dense + BM25 fused with Reciprocal Rank Fusion, then cross-encoder reranked. Best default.",
        parameters={"type": "object", "properties": {"query": _QUERY, "top_k": _TOPK, "reason": _REASON}, "required": ["query"]},
    ),
]

_ENTITY = {"type": "string", "description": "Entity name, e.g. 'BERT', 'Natural Questions', 'BLEU'."}
GRAPH_TOOL_SPECS = [
    ToolSpec(
        name="graph_entity_search",
        description="Find entities (papers, methods, models, datasets, metrics, tasks) in the knowledge graph by name.",
        parameters={"type": "object", "properties": {"name": _ENTITY, "reason": _REASON}, "required": ["name"]},
    ),
    ToolSpec(
        name="graph_relationship_search",
        description="List direct relationships of an entity (PROPOSES, USES, EVALUATED_ON, IMPROVES, CITES, AUTHORS, RELATED_TO).",
        parameters={
            "type": "object",
            "properties": {
                "entity": _ENTITY,
                "relation": {"type": "string", "description": "Optional relation type filter.",
                             "enum": ["PROPOSES", "USES", "EVALUATED_ON", "IMPROVES", "CITES", "AUTHORS", "RELATED_TO"]},
                "reason": _REASON,
            },
            "required": ["entity"],
        },
    ),
    ToolSpec(
        name="graph_multi_hop_search",
        description="Find multi-hop paths from a source entity (optionally to a target entity), up to max_hops edges.",
        parameters={
            "type": "object",
            "properties": {
                "source": _ENTITY,
                "target": {"type": "string", "description": "Optional target entity name."},
                "max_hops": {"type": "integer", "minimum": 1, "maximum": 4},
                "reason": _REASON,
            },
            "required": ["source"],
        },
    ),
]


@dataclass
class ToolResult:
    passages: list[RetrievedChunk] = field(default_factory=list)
    facts: list[GraphFact] = field(default_factory=list)
    log: ToolCallLog | None = None


def _clean_str(v: Any, name: str, max_len: int = 300) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"argument '{name}' must be a non-empty string")
    return v.strip()[:max_len]


def _clamp_int(v: Any, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(int(v), hi))
    except (TypeError, ValueError):
        return default


class ToolRegistry:
    """Binds tool names to the real retrieval / graph implementations."""

    def __init__(self, services, default_top_k: int = 5) -> None:
        self.svc = services
        # Also the MINIMUM per retrieval call: small LLMs ask for top_k=1..3, which starved the
        # synthesizer (benchmark runs 1-2); the agent never gets less evidence than the fixed pipelines.
        self.default_top_k = default_top_k
        self._impl: dict[str, Callable[[dict[str, Any]], ToolResult]] = {
            "vector_search": self._vector,
            "bm25_search": self._bm25,
            "hybrid_search": self._hybrid,
            "graph_entity_search": self._entity,
            "graph_relationship_search": self._relationship,
            "graph_multi_hop_search": self._multi_hop,
        }

    @property
    def graph_available(self) -> bool:
        return self.svc.graph is not None

    def names(self) -> list[str]:
        return list(self._impl)

    def execute(self, name: str, args: dict[str, Any], node: str, selected_by: str = "llm") -> ToolResult:
        """Validate + run a tool; never raises (errors are captured in the log entry)."""
        args = dict(args or {})
        reason = str(args.pop("reason", "") or "")[:300]
        entry = ToolCallLog(node=node, tool=name, arguments=args, reason=reason, selected_by=selected_by)
        t0 = time.perf_counter()
        result = ToolResult()
        try:
            impl = self._impl.get(name)
            if impl is None:
                raise ValueError(f"unknown tool '{name}'")
            result = impl(args)
            entry.n_results = len(result.passages) + len(result.facts)
        except Exception as exc:
            entry.error = str(exc)[:300]
            log.warning("tool failed", extra={"tool": name, "error": entry.error})
        entry.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        result.log = entry
        log.info("tool call", extra=entry.model_dump())
        return result

    # ------------------------------------------------------------ retrieval tools
    def _vector(self, a: dict) -> ToolResult:
        return ToolResult(passages=self.svc.retrieval.dense(_clean_str(a.get("query"), "query"), _clamp_int(a.get("top_k"), self.default_top_k, self.default_top_k, 8)))

    def _bm25(self, a: dict) -> ToolResult:
        return ToolResult(passages=self.svc.retrieval.sparse(_clean_str(a.get("query"), "query"), _clamp_int(a.get("top_k"), self.default_top_k, self.default_top_k, 8)))

    def _hybrid(self, a: dict) -> ToolResult:
        return ToolResult(passages=self.svc.retrieval.hybrid(_clean_str(a.get("query"), "query"), _clamp_int(a.get("top_k"), self.default_top_k, self.default_top_k, 8)))

    # ------------------------------------------------------------ graph tools
    def _graph(self):
        if self.svc.graph is None:
            raise RuntimeError(f"knowledge graph unavailable: {self.svc.graph_error}")
        return self.svc.graph

    def _with_names(self, facts: list[GraphFact]) -> list[GraphFact]:
        names = self.svc.doc_names()
        return [f.model_copy(update={"doc_name": names.get(f.doc_id or "", f.doc_name)}) for f in facts]

    def _entity(self, a: dict) -> ToolResult:
        g = self._graph()
        rows = g.entity_search(_clean_str(a.get("name"), "name", 100), limit=5)
        facts: list[GraphFact] = []
        for r in rows[:3]:  # entity hits are expanded into their direct relations as evidence
            facts.extend(g.relationship_search(r["name"], limit=10))
        return ToolResult(facts=self._with_names(facts))

    def _relationship(self, a: dict) -> ToolResult:
        rel = a.get("relation") or None
        facts = self._graph().relationship_search(_clean_str(a.get("entity"), "entity", 100), relation=rel, limit=25)
        return ToolResult(facts=self._with_names(facts))

    def _multi_hop(self, a: dict) -> ToolResult:
        target = a.get("target")
        target = target.strip()[:100] if isinstance(target, str) and target.strip() else None
        paths = self._graph().multi_hop(
            _clean_str(a.get("source"), "source", 100), target, _clamp_int(a.get("max_hops"), 3, 1, 4), limit=10
        )
        facts: list[GraphFact] = []
        for p in paths:
            for f in p:
                if f not in facts:
                    facts.append(f)
        return ToolResult(facts=self._with_names(facts[:30]))
