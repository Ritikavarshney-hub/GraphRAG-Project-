"""Evidence-grounded answer generation with numbered citations."""

from __future__ import annotations

import re

from app.agents.state import AgentState
from app.llm.base import LLMClient
from app.models import GraphFact, RetrievedChunk

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"
ABSTAIN_MESSAGE = "I could not find enough evidence in the indexed papers to answer this question."
_CITE = re.compile(r"\[(G?\d+)\]")

SYNTH_SYSTEM = (
    "You answer questions about research papers using ONLY the provided evidence. "
    "Every sentence must end with citations like [1] or [G2] pointing to the evidence used. "
    "Never use outside knowledge. If the evidence does not contain the answer, reply exactly: "
    f"{ABSTAIN_TOKEN}: <one-sentence reason>."
)


def format_evidence(passages: list[RetrievedChunk], facts: list[GraphFact]) -> str:
    lines = ["Passages:"]
    for i, p in enumerate(passages, 1):
        lines.append(f"[{i}] ({p.doc_name}, page {p.page_number}) {p.text}")
    if facts:
        lines.append("\nKnowledge-graph facts:")
        for i, f in enumerate(facts, 1):
            src = f" ({f.doc_name or f.doc_id}, page {f.page_number})" if f.page_number else ""
            ev = f' evidence: "{f.evidence}"' if f.evidence else ""
            lines.append(f"[G{i}] {f.subject} -{f.relation}-> {f.object}{src}{ev}")
    return "\n".join(lines)


def extract_citations(answer: str) -> list[str]:
    return list(dict.fromkeys(m.group(1) for m in _CITE.finditer(answer)))


def generate_answer(
    question: str, passages: list[RetrievedChunk], facts: list[GraphFact], llm: LLMClient, purpose: str = "synthesis"
) -> tuple[str, bool]:
    """Return (answer, abstained). Abstains without an LLM call when there is no evidence at all."""
    if not passages and not facts:
        return ABSTAIN_MESSAGE, True
    prompt = (
        f"{format_evidence(passages, facts)}\n\nQuestion: {question}\n\n"
        "Write a concise answer (2-6 sentences) using only the evidence above, citing evidence ids after each "
        f"sentence. If the evidence is insufficient, reply '{ABSTAIN_TOKEN}: <reason>'."
    )
    text = llm.generate(prompt, SYNTH_SYSTEM, purpose=purpose).text.strip()
    if not text or ABSTAIN_TOKEN in text[:80].upper().replace(" ", "_"):
        return ABSTAIN_MESSAGE + (f" ({text.split(':', 1)[1].strip()})" if ":" in text else ""), True
    return text, False


def build_citations(answer: str, passages: list[RetrievedChunk], facts: list[GraphFact]) -> list[dict]:
    """Resolve citation ids in the answer to document/page sources."""
    out = []
    for cid in extract_citations(answer):
        if cid.startswith("G"):
            idx = int(cid[1:]) - 1
            if 0 <= idx < len(facts):
                f = facts[idx]
                out.append({"id": cid, "kind": "graph", "doc_id": f.doc_id, "doc_name": f.doc_name,
                            "page_number": f.page_number, "text": f.as_text() + (f" — \"{f.evidence}\"" if f.evidence else "")})
        else:
            idx = int(cid) - 1
            if 0 <= idx < len(passages):
                p = passages[idx]
                out.append({"id": cid, "kind": "passage", "doc_id": p.doc_id, "doc_name": p.doc_name,
                            "page_number": p.page_number, "chunk_id": p.chunk_id, "text": p.text})
    return out


def synthesize_node(state: AgentState, llm: LLMClient) -> dict:
    passages = [RetrievedChunk.model_validate(p) for p in state.get("passages", [])]
    facts = [GraphFact.model_validate(f) for f in state.get("facts", [])]
    errors = list(state.get("errors", []))
    try:
        answer, abstained = generate_answer(state["question"], passages, facts, llm)
    except Exception as exc:
        errors.append(f"synthesis: {exc}")
        answer, abstained = ABSTAIN_MESSAGE + " (answer generation failed)", True
    return {
        "draft_answer": answer,
        "abstained": abstained,
        "steps": state.get("steps", 0) + 1,
        "trace": state.get("trace", []) + ["synthesize"],
        "errors": errors,
    }
