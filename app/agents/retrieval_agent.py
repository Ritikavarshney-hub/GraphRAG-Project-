"""Retrieval node: the LLM selects retrieval tools via function calling; we execute them."""

from __future__ import annotations

from app.agents.state import AgentState, Plan
from app.agents.tools import RETRIEVAL_TOOL_SPECS, ToolRegistry
from app.llm.base import LLMClient
from app.logging_config import get_logger
from app.models import RetrievedChunk

log = get_logger(__name__)

MAX_TOOL_CALLS = 4
MAX_PASSAGES = 10

RETRIEVAL_SYSTEM = (
    "You are the retrieval module of a research-paper QA agent. Call the search tools needed to find "
    "evidence. Use bm25_search for exact names/numbers, vector_search for conceptual questions and "
    "hybrid_search as the robust default. Issue one call per sub-question."
)


def _prompt(question: str, plan: Plan, retry_context: str) -> str:
    parts = [f"Question: {question}"]
    if plan.sub_questions:
        parts.append("Sub-questions:\n" + "\n".join(f"- {q}" for q in plan.sub_questions))
    if plan.key_entities:
        parts.append("Key entities: " + ", ".join(plan.key_entities))
    if retry_context:
        parts.append(retry_context)
    parts.append("Call the search tool(s) now.")
    return "\n\n".join(parts)


def merge_passages(groups: list[list[RetrievedChunk]], existing: list[RetrievedChunk], limit: int) -> list[RetrievedChunk]:
    """Round-robin interleave results of several tool calls (keeps evidence for every sub-question), dedup by chunk."""
    out = list(existing)
    seen = {p.chunk_id for p in out}
    depth = max((len(g) for g in groups), default=0)
    for i in range(depth):
        for g in groups:
            if i < len(g) and g[i].chunk_id not in seen:
                out.append(g[i])
                seen.add(g[i].chunk_id)
    return out[:limit]


def retrieval_node(state: AgentState, llm: LLMClient, tools: ToolRegistry) -> dict:
    plan = Plan.model_validate(state.get("plan") or {})
    question = state["question"]
    retries = state.get("retries", 0)
    retry_context = ""
    if retries > 0:
        ver = state.get("verification") or {}
        retry_context = (
            "This is a RETRY: the previous evidence did not support the answer. "
            f"Queries already tried: {state.get('queries_tried', [])}. "
            f"Unsupported claims: {ver.get('unsupported_claims', [])[:3]}. "
            "Use DIFFERENT, more specific queries (other keywords, synonyms, or the exact entity names)."
        )
    logs = list(state.get("tool_calls", []))
    errors = list(state.get("errors", []))
    groups: list[list[RetrievedChunk]] = []
    queries = list(state.get("queries_tried", []))

    calls = []
    try:
        resp = llm.generate(_prompt(question, plan, retry_context), RETRIEVAL_SYSTEM, tools=RETRIEVAL_TOOL_SPECS, purpose="retrieval_tool_selection")
        calls = [c for c in resp.tool_calls if c.name in {"vector_search", "bm25_search", "hybrid_search"}][:MAX_TOOL_CALLS]
    except Exception as exc:
        errors.append(f"retrieval tool selection: {exc}")

    unsupported = (state.get("verification") or {}).get("unsupported_claims", []) if retries > 0 else []
    for c in calls:
        args = dict(c.arguments)
        q = str(args.get("query", "")).strip()
        selected_by = "llm"
        if retries > 0 and q.lower() in {x.lower() for x in queries} and unsupported:
            # LLM repeated a query that already failed: search for the unsupported claim instead.
            args["query"], selected_by = unsupported.pop(0)[:300], "retry_claim"
        res = tools.execute(c.name, args, node="retrieve", selected_by=selected_by)
        logs.append(res.log.model_dump())
        groups.append(res.passages)
        queries.append(str(args.get("query", "")))

    if retries == 0 and plan.sub_questions and calls:
        # Plan coverage: every planned sub-question gets searched even if the LLM issued fewer calls.
        for sq in plan.sub_questions[len(calls):]:
            res = tools.execute("hybrid_search", {"query": sq, "reason": "sub-question not covered by LLM tool calls"},
                                node="retrieve", selected_by="plan_coverage")
            logs.append(res.log.model_dump())
            groups.append(res.passages)
            queries.append(sq)

    if not any(groups):
        # Transparent fallback: LLM issued no usable call -> hybrid search on the raw question(s).
        fallback_queries = [question] + (plan.sub_questions if retries == 0 else [])
        for q in fallback_queries[:3]:
            res = tools.execute("hybrid_search", {"query": q, "reason": "fallback: no valid LLM tool call"}, node="retrieve", selected_by="fallback")
            logs.append(res.log.model_dump())
            groups.append(res.passages)
            queries.append(q)

    existing = [RetrievedChunk.model_validate(p) for p in state.get("passages", [])] if retries > 0 else []
    # On retry new evidence goes first, old evidence is kept as context.
    merged = merge_passages(groups, [], MAX_PASSAGES)
    if existing:
        merged = merge_passages([merged, existing], [], MAX_PASSAGES)
    return {
        "passages": [p.model_dump() for p in merged],
        "tool_calls": logs,
        "queries_tried": queries,
        "steps": state.get("steps", 0) + 1,
        "trace": state.get("trace", []) + ["retrieve"],
        "errors": errors,
    }
