"""Verification node: deterministic citation checks + LLM claim-support check, then routing decision."""

from __future__ import annotations

import re

from app.agents.state import AgentState, Verification
from app.agents.synthesizer import ABSTAIN_MESSAGE, extract_citations
from app.llm.base import LLMClient
from app.models import GraphFact, RetrievedChunk

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")

VERIFY_SYSTEM = "You are a strict fact-checker. Reply with one JSON object only."
VERIFY_PROMPT = """For each claim below, decide whether it is fully supported by the evidence.
A claim is supported only if the evidence states it (paraphrase is fine; outside knowledge is not).
For supported claims list the evidence ids (e.g. "3" or "G2") that support it.

Evidence:
{evidence}

Claims:
{claims}

JSON shape: {{"claims": [{{"id": 1, "supported": true, "evidence_ids": ["3"], "reason": "short"}}]}}
"""


def split_claims(answer: str) -> list[str]:
    return [s.strip() for s in _SENT.split(answer) if len(s.strip()) > 3]


def _all_evidence(passages: list[RetrievedChunk], facts: list[GraphFact]) -> list[str]:
    out = [f"[{i}] {p.text}" for i, p in enumerate(passages, 1)]
    out += [f"[G{i}] {f.as_text()}" + (f' "{f.evidence}"' if f.evidence else "") for i, f in enumerate(facts, 1)]
    return out


def citation_check(answer: str, n_passages: int, n_facts: int) -> tuple[list[str], int]:
    """Return (invalid citation ids, number of sentences without any citation)."""
    invalid = []
    for cid in extract_citations(answer):
        idx = int(cid[1:]) if cid.startswith("G") else int(cid)
        limit = n_facts if cid.startswith("G") else n_passages
        if not 1 <= idx <= limit:
            invalid.append(cid)
    uncited = sum(1 for s in split_claims(answer) if not extract_citations(s))
    return invalid, uncited


def _evidence_for(claim: str, passages: list[RetrievedChunk], facts: list[GraphFact]) -> list[str]:
    out = []
    for cid in extract_citations(claim):
        if cid.startswith("G"):
            i = int(cid[1:]) - 1
            if 0 <= i < len(facts):
                f = facts[i]
                out.append(f"[{cid}] {f.as_text()}" + (f' "{f.evidence}"' if f.evidence else ""))
        else:
            i = int(cid) - 1
            if 0 <= i < len(passages):
                out.append(f"[{cid}] {passages[i].text}")
    return out


def check_claims(
    answer: str, passages: list[RetrievedChunk], facts: list[GraphFact], llm: LLMClient, purpose: str = "verification"
) -> Verification:
    """Claim-level support check. Uncited claims are unsupported by definition (no LLM needed)."""
    claims = split_claims(answer)
    invalid, uncited = citation_check(answer, len(passages), len(facts))
    ver = Verification(total_claims=len(claims), invalid_citations=invalid, uncited_sentences=uncited)
    if not claims:
        return ver
    to_check, ev_lines, unsupported = [], {}, []
    all_ev = _all_evidence(passages, facts)
    for i, c in enumerate(claims, 1):
        ev = _evidence_for(c, passages, facts) or all_ev  # uncited claims are checked against everything
        if not ev:
            unsupported.append(c)
            continue
        to_check.append((i, c))
        for line in ev:
            ev_lines[line[: line.index("]") + 1]] = line
    if to_check:
        raw = llm.generate_json(
            VERIFY_PROMPT.format(
                evidence="\n".join(ev_lines.values()),
                claims="\n".join(f"{i}. {c}" for i, c in to_check),
            ),
            VERIFY_SYSTEM,
            purpose=purpose,
        )
        verdicts: dict[int, tuple[bool, list[str]]] = {}
        for item in raw.get("claims", []) or []:
            try:
                ids = [str(x).strip("[] ") for x in (item.get("evidence_ids") or [])]
                verdicts[int(item.get("id"))] = (bool(item.get("supported")), ids)
            except (TypeError, ValueError):
                continue
        valid_ids = {f"{i}" for i in range(1, len(passages) + 1)} | {f"G{i}" for i in range(1, len(facts) + 1)}
        for i, c in to_check:
            ok, ids = verdicts.get(i, (False, []))  # missing verdict counts as unsupported (conservative)
            if not ok:
                unsupported.append(c)
            elif not extract_citations(c):
                ids = [x for x in ids if x in valid_ids]
                if ids:  # post-hoc attribution for a supported but uncited claim
                    ver.attributions[c] = ids
                else:
                    unsupported.append(c)
    ver.unsupported_claims = unsupported
    ver.supported_claims = len(claims) - len(unsupported)
    ver.unsupported_rate = len(unsupported) / len(claims)
    return ver


def verify_node(state: AgentState, llm: LLMClient, max_retries: int, threshold: float) -> dict:
    passages = [RetrievedChunk.model_validate(p) for p in state.get("passages", [])]
    facts = [GraphFact.model_validate(f) for f in state.get("facts", [])]
    draft = state.get("draft_answer", "")
    retries = state.get("retries", 0)
    errors = list(state.get("errors", []))
    can_retry = retries < max_retries

    if state.get("abstained"):
        ver = Verification(decision="retry" if can_retry else "abstain",
                           notes="draft abstained: evidence insufficient")
    else:
        try:
            ver = check_claims(draft, passages, facts, llm)
        except Exception as exc:
            errors.append(f"verification: {exc}")
            ver = Verification(notes=f"LLM verification failed ({exc}); only citation checks applied")
            ver.invalid_citations, ver.uncited_sentences = citation_check(draft, len(passages), len(facts))
        if ver.total_claims and ver.supported_claims == 0:
            ver.decision = "retry" if can_retry else "abstain"
        elif ver.unsupported_rate > threshold and can_retry:
            ver.decision = "retry"
        elif ver.unsupported_claims:
            ver.decision = "accept_with_removals"
        else:
            ver.decision = "accept"

    update: dict = {
        "verification": ver.model_dump(),
        "steps": state.get("steps", 0) + 1,
        "trace": state.get("trace", []) + ["verify"],
        "errors": errors,
    }
    if ver.decision == "retry":
        update["retries"] = retries + 1
    return update


def finalize_answer(state: AgentState) -> tuple[str, bool]:
    """Produce the user-facing answer from the draft and the verification decision."""
    ver = Verification.model_validate(state.get("verification") or {})
    draft = state.get("draft_answer", "")
    if state.get("abstained") or ver.decision in ("abstain", "retry"):
        if state.get("abstained"):
            return draft or ABSTAIN_MESSAGE, True
        return ABSTAIN_MESSAGE + " (the drafted answer was not supported by the retrieved evidence)", True
    claims = split_claims(draft)
    if ver.attributions:  # add citations the verifier attributed to uncited-but-supported claims
        claims = [_attach(c, ver.attributions[c]) if c in ver.attributions else c for c in claims]
    if ver.decision == "accept_with_removals":
        bad = set(ver.unsupported_claims)
        kept = [c for c in claims if c not in bad]
        if not kept:
            return ABSTAIN_MESSAGE, True
        return " ".join(kept), False
    return " ".join(claims) if ver.attributions else draft, False


def _attach(claim: str, ids: list[str]) -> str:
    marks = "".join(f"[{i}]" for i in ids)
    m = re.search(r"[.!?]$", claim)
    return f"{claim[:-1]} {marks}{claim[-1]}" if m else f"{claim} {marks}"
