"""Planner node: classifies the question, decomposes multi-hop questions, decides on graph use."""

from __future__ import annotations

import re

from app.agents.state import AgentState, Plan
from app.llm.base import LLMClient
from app.logging_config import get_logger

log = get_logger(__name__)

PLANNER_SYSTEM = "You are the planning module of a research-paper QA agent. Reply with one JSON object only."

PLANNER_PROMPT = """Analyse the user question about a collection of research papers.

Question: {question}

Decide:
- complexity: "simple" if one passage lookup can answer it; "complex" if it needs combining facts
  from several passages/papers, relations between entities, or a comparison.
- question_type: one of "single_hop", "multi_hop", "relationship", "comparison".
- needs_graph: true if relations between papers/methods/models/datasets (which paper proposes X, what X uses,
  what X is evaluated on, what improves X, chains like A->B->C) would help. False for simple factual lookups.
- sub_questions: for complex questions, 2-3 self-contained sub-questions to retrieve separately; [] if simple.
- key_entities: names of papers, methods, models, datasets or metrics mentioned in the question.

JSON shape:
{{"complexity": "simple", "question_type": "single_hop", "needs_graph": false,
  "sub_questions": [], "key_entities": ["..."], "reasoning": "one sentence"}}
"""

_COMPLEX_CUES = re.compile(
    r"\b(compare|comparison|versus|vs\.?|difference|differ|both|relationship|related|which (paper|model|method)s?|"
    r"built on|based on|uses?|improv\w*|evaluated on|chain|through|and how|and what|and which|underlying|initiali[sz]ed)\b",
    re.I,
)


def heuristic_plan(question: str) -> Plan:
    """Deterministic fallback used ONLY when the LLM plan cannot be parsed (logged as source=fallback)."""
    complex_ = bool(_COMPLEX_CUES.search(question))
    ents = re.findall(r"\b([A-Z][A-Za-z0-9\-]*[A-Z0-9][A-Za-z0-9\-]*|[A-Z][a-z]+(?: [A-Z][a-z]+)+)\b", question)
    return Plan(
        complexity="complex" if complex_ else "simple",
        question_type="multi_hop" if complex_ else "single_hop",
        needs_graph=complex_,
        key_entities=list(dict.fromkeys(ents))[:5],
        reasoning="heuristic fallback plan (LLM planner output unavailable)",
        source="fallback",
    )


def plan_question(question: str, llm: LLMClient) -> tuple[Plan, str | None]:
    try:
        raw = llm.generate_json(PLANNER_PROMPT.format(question=question), PLANNER_SYSTEM, purpose="planner")
        plan = Plan(
            complexity="complex" if str(raw.get("complexity", "")).lower() == "complex" else "simple",
            question_type=str(raw.get("question_type") or "single_hop")[:40],
            needs_graph=bool(raw.get("needs_graph", False)),
            sub_questions=[str(q)[:300] for q in (raw.get("sub_questions") or []) if str(q).strip()][:3],
            key_entities=[str(e)[:80] for e in (raw.get("key_entities") or []) if str(e).strip()][:6],
            reasoning=str(raw.get("reasoning", ""))[:400],
        )
        if plan.question_type in ("multi_hop", "relationship", "comparison") and plan.complexity == "simple":
            plan.complexity = "complex"
        return plan, None
    except Exception as exc:
        log.warning("planner failed; using heuristic plan", extra={"error": str(exc)[:200]})
        return heuristic_plan(question), f"planner: {exc}"


def planner_node(state: AgentState, llm: LLMClient, graph_available: bool) -> dict:
    plan, err = plan_question(state["question"], llm)
    if plan.source == "llm" and plan.complexity == "simple" and _COMPLEX_CUES.search(state["question"]):
        # Router backstop: small LLMs under-classify complexity (benchmark run 1: 35/37 "simple").
        # Lexical cues (compare / relationship / uses / which ... and ...) upgrade the plan.
        plan.complexity, plan.needs_graph = "complex", True
        if plan.question_type == "single_hop":
            plan.question_type = "multi_hop"
        plan.reasoning += " [router: upgraded to complex by lexical complexity cues]"
    if plan.needs_graph and not graph_available:
        plan.needs_graph = False
        plan.reasoning += " [graph requested but Neo4j unavailable]"
    if plan.complexity == "simple":
        plan.needs_graph = False  # lightweight path: no graph reasoning for simple lookups
    return {
        "plan": plan.model_dump(),
        "steps": state.get("steps", 0) + 1,
        "trace": state.get("trace", []) + ["planner"],
        "errors": state.get("errors", []) + ([err] if err else []),
    }
