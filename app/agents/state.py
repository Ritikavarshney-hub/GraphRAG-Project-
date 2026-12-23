"""Typed state shared by all LangGraph nodes."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class Plan(BaseModel):
    complexity: Literal["simple", "complex"] = "simple"
    question_type: str = "single_hop"
    needs_graph: bool = False
    sub_questions: list[str] = Field(default_factory=list)
    key_entities: list[str] = Field(default_factory=list)
    reasoning: str = ""
    source: Literal["llm", "fallback"] = "llm"


class Verification(BaseModel):
    supported_claims: int = 0
    total_claims: int = 0
    unsupported_claims: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    uncited_sentences: int = 0
    unsupported_rate: float = 0.0
    decision: Literal["accept", "retry", "abstain", "accept_with_removals"] = "accept"
    # claim -> evidence ids the verifier found for a supported claim that had no citation (post-hoc attribution)
    attributions: dict[str, list[str]] = Field(default_factory=dict)
    notes: str = ""


class AgentState(TypedDict, total=False):
    question: str
    plan: dict[str, Any]
    passages: list[dict[str, Any]]  # RetrievedChunk dumps, in evidence order
    facts: list[dict[str, Any]]  # GraphFact dumps
    tool_calls: list[dict[str, Any]]  # ToolCallLog dumps
    queries_tried: list[str]
    draft_answer: str
    answer: str
    citations: list[dict[str, Any]]
    verification: dict[str, Any]
    abstained: bool
    retries: int
    steps: int
    trace: list[str]  # node execution order
    errors: list[str]
    graph_done: bool
