"""Knowledge-graph schema: entity types, relation types and allowed (source, relation, target) patterns.

Labels and relationship types are interpolated into Cypher ONLY after validation against
these whitelists; every value is passed as a query parameter.
"""

from __future__ import annotations

ENTITY_TYPES = ("ResearchPaper", "Author", "Method", "Model", "Dataset", "Concept", "Metric", "Task")
RELATION_TYPES = ("PROPOSES", "USES", "EVALUATED_ON", "IMPROVES", "CITES", "AUTHORS", "RELATED_TO")

# Map loose LLM type names onto the schema.
TYPE_ALIASES = {
    "paper": "ResearchPaper", "researchpaper": "ResearchPaper", "publication": "ResearchPaper",
    "author": "Author", "person": "Author", "researcher": "Author",
    "method": "Method", "algorithm": "Method", "technique": "Method", "approach": "Method",
    "objective": "Method", "framework": "Method", "loss": "Method", "trainingobjective": "Method",
    "model": "Model", "architecture": "Model", "network": "Model", "system": "Model",
    "dataset": "Dataset", "benchmark": "Dataset", "corpus": "Dataset", "data": "Dataset",
    "concept": "Concept", "idea": "Concept", "component": "Concept", "technology": "Concept",
    "metric": "Metric", "measure": "Metric", "score": "Metric", "evaluationmetric": "Metric",
    "task": "Task", "problem": "Task", "application": "Task",
}

RELATION_ALIASES = {
    "INTRODUCES": "PROPOSES", "PRESENTS": "PROPOSES", "PROPOSED": "PROPOSES",
    "UTILIZES": "USES", "EMPLOYS": "USES", "BASED_ON": "USES", "BUILDS_ON": "USES", "USED": "USES",
    "EVALUATES_ON": "EVALUATED_ON", "TESTED_ON": "EVALUATED_ON", "BENCHMARKED_ON": "EVALUATED_ON",
    "EVALUATED_WITH": "EVALUATED_ON", "MEASURED_BY": "EVALUATED_ON",
    "OUTPERFORMS": "IMPROVES", "IMPROVES_ON": "IMPROVES", "IMPROVES_UPON": "IMPROVES", "EXTENDS": "IMPROVES",
    "REFERENCES": "CITES", "CITED": "CITES",
    "AUTHORED": "AUTHORS", "WROTE": "AUTHORS", "AUTHOR_OF": "AUTHORS",
    "RELATED": "RELATED_TO", "ASSOCIATED_WITH": "RELATED_TO", "PART_OF": "RELATED_TO", "COMPARED_TO": "RELATED_TO",
}

_ANY = set(ENTITY_TYPES)
_ARTIFACT = {"Method", "Model"}

# relation -> (allowed source types, allowed target types)
ALLOWED_PATTERNS: dict[str, tuple[set[str], set[str]]] = {
    "PROPOSES": ({"ResearchPaper"}, {"Method", "Model", "Dataset", "Metric", "Concept", "Task"}),
    "USES": ({"ResearchPaper"} | _ARTIFACT, _ARTIFACT | {"Dataset", "Concept", "Metric"}),
    "EVALUATED_ON": ({"ResearchPaper"} | _ARTIFACT, {"Dataset", "Task", "Metric"}),
    "IMPROVES": ({"ResearchPaper"} | _ARTIFACT, _ARTIFACT | {"Task", "Metric"}),
    "CITES": ({"ResearchPaper"}, {"ResearchPaper"}),
    "AUTHORS": ({"Author"}, {"ResearchPaper"}),
    "RELATED_TO": (_ANY - {"Author"}, _ANY - {"Author"}),
}


def normalize_type(raw: str | None) -> str | None:
    if not raw:
        return None
    if raw in ENTITY_TYPES:
        return raw
    key = "".join(ch for ch in raw.lower() if ch.isalpha())
    return TYPE_ALIASES.get(key)


def normalize_relation(raw: str | None) -> str | None:
    if not raw:
        return None
    rel = raw.strip().upper().replace(" ", "_").replace("-", "_")
    if rel in RELATION_TYPES:
        return rel
    return RELATION_ALIASES.get(rel)


def is_allowed(relation: str, source_type: str, target_type: str) -> bool:
    pattern = ALLOWED_PATTERNS.get(relation)
    return bool(pattern and source_type in pattern[0] and target_type in pattern[1])
