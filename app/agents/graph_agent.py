"""Graph reasoning node: the LLM picks graph tools (entity / relationship / multi-hop) and we run them."""

from __future__ import annotations

from app.agents.state import AgentState, Plan
from app.agents.tools import GRAPH_TOOL_SPECS, ToolRegistry
from app.llm.base import LLMClient
from app.models import GraphFact

MAX_GRAPH_CALLS = 4
MAX_FACTS = 8

GRAPH_SYSTEM = (
    "You are the knowledge-graph reasoning module of a research-paper QA agent. The graph contains "
    "ResearchPaper, Author, Method, Model, Dataset, Concept, Metric and Task nodes linked by PROPOSES, USES, "
    "EVALUATED_ON, IMPROVES, CITES, AUTHORS and RELATED_TO. Call graph tools to collect relationship evidence. "
    "Use graph_multi_hop_search with source and target when the question links two entities."
)


def rank_facts(facts: list[GraphFact], text: str) -> list[GraphFact]:
    """Order facts by token overlap with the question context (stable for ties); a small synthesizer
    is easily distracted by many loosely related triples (benchmark run 2)."""
    from app.retrieval.sparse import tokenize

    q = set(tokenize(text))

    def score(f: GraphFact) -> int:
        return len(q & set(tokenize(f"{f.subject} {f.relation.replace('_', ' ')} {f.object} {f.evidence or ''}")))

    return sorted(facts, key=score, reverse=True)


def graph_node(state: AgentState, llm: LLMClient, tools: ToolRegistry) -> dict:
    plan = Plan.model_validate(state.get("plan") or {})
    logs = list(state.get("tool_calls", []))
    errors = list(state.get("errors", []))
    facts: list[GraphFact] = []
    prompt = (
        f"Question: {state['question']}\n\nKey entities: {', '.join(plan.key_entities) or '(none identified)'}\n"
        + (f"Sub-questions: {plan.sub_questions}\n" if plan.sub_questions else "")
        + "\nCall the graph tool(s) now."
    )
    calls = []
    try:
        resp = llm.generate(prompt, GRAPH_SYSTEM, tools=GRAPH_TOOL_SPECS, purpose="graph_tool_selection")
        calls = [c for c in resp.tool_calls if c.name.startswith("graph_")][:MAX_GRAPH_CALLS]
    except Exception as exc:
        errors.append(f"graph tool selection: {exc}")

    selected_by = "llm"
    if not calls and plan.key_entities:
        from app.llm.base import ToolCall

        selected_by = "fallback"
        calls = [ToolCall(name="graph_relationship_search", arguments={"entity": e, "reason": "fallback: no valid LLM tool call"})
                 for e in plan.key_entities[:3]]

    for c in calls:
        res = tools.execute(c.name, c.arguments, node="graph_reason", selected_by=selected_by)
        logs.append(res.log.model_dump())
        for f in res.facts:
            if f not in facts:
                facts.append(f)

    facts = rank_facts(facts, " ".join([state["question"], *plan.sub_questions, *plan.key_entities]))
    return {
        "facts": [f.model_dump() for f in facts[:MAX_FACTS]],
        "tool_calls": logs,
        "graph_done": True,
        "steps": state.get("steps", 0) + 1,
        "trace": state.get("trace", []) + ["graph_reason"],
        "errors": errors,
    }
