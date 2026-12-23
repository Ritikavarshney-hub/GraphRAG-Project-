"""LLM-based entity & relationship extraction with validation, normalisation and resolution."""

from __future__ import annotations

import difflib
import re

from pydantic import BaseModel, Field

from app.knowledge_graph.schema import (
    ENTITY_TYPES,
    RELATION_TYPES,
    is_allowed,
    normalize_relation,
    normalize_type,
)
from app.llm.base import LLMClient
from app.logging_config import get_logger
from app.models import Chunk, DocumentMetadata

log = get_logger(__name__)

THIS_PAPER = "THIS_PAPER"


class Entity(BaseModel):
    key: str  # canonical identity used for MERGE
    name: str
    type: str
    aliases: list[str] = Field(default_factory=list)
    description: str = ""


class Relation(BaseModel):
    source_key: str
    relation: str
    target_key: str
    doc_id: str
    page_number: int | None = None
    evidence: str = ""


class ExtractionResult(BaseModel):
    entities: dict[str, Entity] = Field(default_factory=dict)
    relations: list[Relation] = Field(default_factory=list)
    rejected: list[dict] = Field(default_factory=list)  # invalid LLM outputs, kept for inspection
    llm_calls: int = 0


# ------------------------------------------------------------------ normalisation
_PAREN_ACRONYM = re.compile(r"^(.*?)\s*\(([A-Z][A-Za-z0-9\-]{1,15})\)\s*$")
_PUNCT_EDGES = re.compile(r"^[\s\"'`.,;:()\[\]]+|[\s\"'`.,;:()\[\]]+$")


def clean_name(name: str) -> tuple[str, list[str]]:
    """Return (display name, aliases). 'Masked Language Model (MLM)' -> ('MLM', ['Masked Language Model'])."""
    name = re.sub(r"\s+", " ", (name or "").strip().strip("\"'`"))
    aliases: list[str] = []
    if m := _PAREN_ACRONYM.match(name):  # before edge stripping, which would eat the ")"
        long_form, acronym = _PUNCT_EDGES.sub("", m.group(1)), m.group(2)
        if long_form:
            aliases.append(long_form)
        name = acronym
    return _PUNCT_EDGES.sub("", name), aliases


def canonical_key(name: str) -> str:
    """Case/punctuation-insensitive identity; strips a plural 's' on long tokens."""
    k = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    words = [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in k.split()]
    return " ".join(words)


_ET_AL = re.compile(r"\bet al\b|\(\d{4}|\d{4}\)", re.I)


# Names that only occur in the prompt's few-shot example; small models sometimes copy them.
PROMPT_EXAMPLE_NAMES = frozenset({"foonet"})


def valid_entity_name(name: str, etype: str) -> bool:
    """Reject citation strings, sentences, fragments and prompt-example leakage."""
    if not name or len(name) < 2 or len(name) > 80 or name.lower() in PROMPT_EXAMPLE_NAMES:
        return False
    if _ET_AL.search(name) or name.count("(") != name.count(")"):
        return False
    max_words = 14 if etype == "ResearchPaper" else 6
    return len(name.split()) <= max_words


class EntityResolver:
    """Merges duplicate entities: exact canonical key, alias match, or high string similarity."""

    def __init__(self, known: dict[str, str] | None = None, threshold: float = 0.92) -> None:
        # canonical key -> display name; seed with entities already in the graph
        self.known: dict[str, str] = dict(known or {})
        self.alias_to_key: dict[str, str] = {}
        self.threshold = threshold

    def resolve(self, name: str, aliases: list[str] | None = None) -> str:
        key = canonical_key(name)
        if not key:
            return ""
        if key in self.known:
            return key
        if key in self.alias_to_key:
            return self.alias_to_key[key]
        for alias in aliases or []:
            ak = canonical_key(alias)
            if ak in self.known:
                return ak
            if ak in self.alias_to_key:
                return self.alias_to_key[ak]
        if len(key) >= 6:  # fuzzy only on longer names: 'BERT' vs 'BART' must stay distinct
            match = difflib.get_close_matches(key, [k for k in self.known if len(k) >= 6], n=1, cutoff=self.threshold)
            if match:
                return match[0]
        self.known[key] = name
        for alias in aliases or []:
            self.alias_to_key.setdefault(canonical_key(alias), key)
        return key


# ------------------------------------------------------------------ prompting
EXTRACTION_SYSTEM = (
    "You extract a knowledge graph from research-paper text. Output strictly valid JSON. "
    "Only extract facts explicitly stated in the text. Never invent entities."
)

EXTRACTION_PROMPT = """Paper title: {title}

Extract entities and relationships from the excerpt below.

Entity types: {entity_types}
Relationship types:
- PROPOSES: THIS_PAPER -> the NEW Method/Model/Dataset it introduces (usually 1-3 items named in the
  title/abstract). Never use PROPOSES for prior work, baselines or tools the paper merely uses or cites.
- USES: THIS_PAPER/Method/Model -> existing Method/Model/Dataset/Concept/Metric it builds on or uses
- EVALUATED_ON: THIS_PAPER/Method/Model -> Dataset/Task/Metric it is evaluated on
- IMPROVES: Method/Model -> Method/Model it outperforms or improves
- CITES: THIS_PAPER -> ResearchPaper it cites
- RELATED_TO: any -> any (other meaningful link)

Rules:
- Refer to the paper itself as "THIS_PAPER" (type ResearchPaper).
- Use short canonical names (e.g. "BERT", "Natural Questions", "BLEU", "Transformer").
- "page" is the number from the nearest preceding [Page N] marker.
- "evidence" is a short quote (max 25 words) from the text supporting the relationship.
- Ignore bibliography entries; do not create entities for citations like "Smith et al. (2019)".
- At most 20 relationships, the most important ones.

Example: for "We introduce FooNet, which uses a BERT encoder and is evaluated on SQuAD with F1",
relationships are THIS_PAPER-PROPOSES->FooNet, FooNet-USES->BERT, FooNet-EVALUATED_ON->SQuAD,
FooNet-EVALUATED_ON->F1.

Return JSON exactly in this shape:
{{"entities": [{{"name": "...", "type": "Model", "description": "..."}}],
 "relationships": [{{"source": "THIS_PAPER", "source_type": "ResearchPaper", "relation": "PROPOSES",
   "target": "...", "target_type": "Model", "page": 1, "evidence": "..."}}]}}

Text:
{text}
"""


_CITE_YEAR = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b")
_BIB_MARKERS = re.compile(r"et al\.|In Proceedings|arXiv preprint|Proceedings of|Conference on|Journal of", re.I)


def is_bibliography(text: str) -> bool:
    """Heuristic: reference-list chunks are dense in years and citation boilerplate."""
    words = max(len(text.split()), 1)
    years = len(_CITE_YEAR.findall(text))
    markers = len(_BIB_MARKERS.findall(text))
    return years / words > 0.04 and (years + markers) >= 6


def build_windows(chunks: list[Chunk], max_words: int = 1100, max_windows: int = 8) -> list[tuple[str, list[int]]]:
    """Group consecutive chunks into prompt windows with [Page N] markers.

    If there are more windows than the budget, keep the first two (abstract/intro carry the
    paper's contributions) and sample the rest evenly.
    """
    windows: list[tuple[str, list[int]]] = []
    buf: list[str] = []
    pages: list[int] = []
    words = 0
    last_page = None
    for c in sorted(chunks, key=lambda c: (c.page_number, c.chunk_index)):
        if is_bibliography(c.text):
            continue
        n = len(c.text.split())
        if buf and words + n > max_words:
            windows.append(("\n".join(buf), pages))
            buf, pages, words, last_page = [], [], 0, None
        if c.page_number != last_page:
            buf.append(f"[Page {c.page_number}]")
            pages.append(c.page_number)
            last_page = c.page_number
        buf.append(c.text)
        words += n
    if buf:
        windows.append(("\n".join(buf), pages))
    if len(windows) <= max_windows:
        return windows
    head = windows[:2]
    rest = windows[2:]
    k = max_windows - 2
    step = len(rest) / k
    return head + [rest[int(i * step)] for i in range(k)]


AUTHORS_PROMPT = """Below is the first page of a research paper. List the paper's author names exactly as written
(people only; no affiliations, emails or footnote symbols). If none are visible return an empty list.

JSON: {{"authors": ["First Last", "..."]}}

First page:
{text}
"""
_ORG_WORDS = frozenset("""university institute school research brain google facebook microsoft meta lab labs college
department inc ai deepmind openai corporation center centre group team""".split())
_PERSON = re.compile(r"^[A-Z][\w'.\-]*(?: [A-Z][\w'.\-]*){1,3}$")


def clean_authors(raw: list) -> list[str]:
    """Keep strings that look like person names (2-4 capitalised tokens), strip footnote marks."""
    out: list[str] = []
    for a in raw or []:
        if not isinstance(a, str):
            continue
        name = re.sub(r"[*†‡§∗0-9,]+", "", a).strip()
        if _PERSON.match(name) and not ({w.lower().strip(".") for w in name.split()} & _ORG_WORDS) and name not in out:
            out.append(name)
    return out[:30]


class GraphExtractor:
    def __init__(self, llm: LLMClient, max_calls_per_doc: int = 8) -> None:
        self.llm = llm
        self.max_calls = max_calls_per_doc

    def extract_document(
        self, meta: DocumentMetadata, chunks: list[Chunk], known_entities: dict[str, str] | None = None
    ) -> ExtractionResult:
        """Run LLM extraction over windows of the document and return validated, resolved output."""
        result = ExtractionResult()
        resolver = EntityResolver(known_entities)
        paper_key = f"paper:{meta.doc_id}"
        result.entities[paper_key] = Entity(
            key=paper_key, name=meta.title or meta.doc_name, type="ResearchPaper", aliases=[meta.doc_name]
        )
        authors = meta.authors or self.extract_authors(chunks, result)
        for author in authors:
            name, _ = clean_name(author)
            akey = "author:" + canonical_key(name)
            if name and akey != "author:":
                result.entities[akey] = Entity(key=akey, name=name, type="Author")
                result.relations.append(Relation(source_key=akey, relation="AUTHORS", target_key=paper_key, doc_id=meta.doc_id, page_number=1))

        first_page = " ".join(c.text for c in chunks if c.page_number == 1)
        abstract = f"{meta.title or ''} {first_page}"
        for text, pages in build_windows(chunks, max_windows=self.max_calls):
            prompt = EXTRACTION_PROMPT.format(
                title=meta.title or meta.doc_name, entity_types=", ".join(ENTITY_TYPES), text=text
            )
            try:
                raw = self.llm.generate_json(prompt, EXTRACTION_SYSTEM, purpose="kg_extraction", max_tokens=1600)
            except Exception as exc:
                log.warning("extraction window failed", extra={"doc_id": meta.doc_id, "error": str(exc)[:200]})
                result.rejected.append({"window_pages": pages, "error": str(exc)[:200]})
                continue
            finally:
                result.llm_calls += 1
            self.merge_raw(raw, meta, paper_key, resolver, result, default_page=pages[0] if pages else None,
                           abstract_text=abstract)
        linked = {r.source_key for r in result.relations} | {r.target_key for r in result.relations} | {paper_key}
        result.entities = {k: e for k, e in result.entities.items() if k in linked}
        log.info(
            "graph extraction done",
            extra={"doc_id": meta.doc_id, "entities": len(result.entities), "relations": len(result.relations),
                   "rejected": len(result.rejected), "llm_calls": result.llm_calls},
        )
        return result

    def extract_authors(self, chunks: list[Chunk], result: ExtractionResult | None = None) -> list[str]:
        """Read author names from page 1 with one LLM call (used when PDF metadata has none)."""
        first = " ".join(c.text for c in sorted(chunks, key=lambda c: c.chunk_index) if c.page_number == 1)[:2500]
        if not first:
            return []
        try:
            raw = self.llm.generate_json(AUTHORS_PROMPT.format(text=first), EXTRACTION_SYSTEM, purpose="kg_authors", max_tokens=300)
        except Exception as exc:
            log.warning("author extraction failed", extra={"error": str(exc)[:200]})
            return []
        finally:
            if result is not None:
                result.llm_calls += 1
        # keep only names that literally occur on the first page (no invented authors)
        return [a for a in clean_authors(raw.get("authors", [])) if a.split()[-1] in first]

    @staticmethod
    def merge_raw(
        raw: dict,
        meta: DocumentMetadata,
        paper_key: str,
        resolver: EntityResolver,
        result: ExtractionResult,
        default_page: int | None = None,
        abstract_text: str | None = None,
    ) -> None:
        """Validate one raw LLM JSON payload and merge it into ``result`` (pure, unit-testable).

        If ``abstract_text`` (title + first page) is given, ``THIS_PAPER -PROPOSES-> X`` is kept only when
        X is mentioned there; otherwise it is downgraded to USES (papers announce contributions up front).
        """
        abstract_low = abstract_text.lower() if abstract_text else None
        declared_types: dict[str, str] = {}
        if paper_key not in result.entities:
            result.entities[paper_key] = Entity(key=paper_key, name=meta.title or meta.doc_name, type="ResearchPaper")

        def add_entity(name: str, etype: str | None, description: str = "") -> str | None:
            if not name or not isinstance(name, str):
                return None
            if name.strip().upper() in {THIS_PAPER, "THIS PAPER", "THE PAPER", "OUR PAPER", "WE"}:
                return paper_key
            etype = normalize_type(etype) or declared_types.get(canonical_key(name))
            display, aliases = clean_name(name)
            if not etype or etype == "Author" or not valid_entity_name(display, etype):
                return None
            if etype == "ResearchPaper" and canonical_key(display) == canonical_key(meta.title or ""):
                return paper_key
            key = resolver.resolve(display, aliases)
            if not key:
                return None
            ent = result.entities.get(key)
            if ent is None:
                result.entities[key] = Entity(key=key, name=resolver.known.get(key, display), type=etype,
                                              aliases=aliases, description=str(description)[:300])
            else:
                for a in aliases + ([display] if display != ent.name else []):
                    if a not in ent.aliases:
                        ent.aliases.append(a)
            return key

        for e in raw.get("entities", []) or []:
            if isinstance(e, dict) and isinstance(e.get("name"), str):
                t = normalize_type(e.get("type"))
                if t:
                    declared_types[canonical_key(e["name"])] = t
                add_entity(e.get("name", ""), e.get("type"), e.get("description", ""))

        for r in raw.get("relationships", []) or raw.get("relations", []) or []:
            if not isinstance(r, dict):
                continue
            rel = normalize_relation(r.get("relation"))
            src = add_entity(r.get("source", ""), r.get("source_type") or declared_types.get(canonical_key(str(r.get("source", "")))))
            tgt = add_entity(r.get("target", ""), r.get("target_type") or declared_types.get(canonical_key(str(r.get("target", "")))))
            reason = None
            if rel is None or rel not in RELATION_TYPES:
                reason = f"unknown relation {r.get('relation')!r}"
            elif not src or not tgt:
                reason = "unresolvable entity"
            elif src == tgt:
                reason = "self loop"
            else:
                st, tt = result.entities[src].type, result.entities[tgt].type
                if not is_allowed(rel, st, tt):
                    if is_allowed("RELATED_TO", st, tt):
                        rel = "RELATED_TO"  # keep the link but downgrade the unsupported semantic type
                    else:
                        reason = f"pattern {st}-{rel}->{tt} not allowed"
            if not reason and rel == "PROPOSES" and src == paper_key and abstract_low is not None:
                ent = result.entities[tgt]
                names = [ent.name] + ent.aliases
                if not any(n and n.lower() in abstract_low for n in names):
                    st, tt = "ResearchPaper", ent.type
                    rel = "USES" if is_allowed("USES", st, tt) else "RELATED_TO"
            if reason:
                result.rejected.append({"raw": r, "reason": reason})
                continue
            page = r.get("page")
            try:
                page = int(page) if page is not None else default_page
            except (TypeError, ValueError):
                page = default_page
            if page is not None and meta.page_count and not (1 <= page <= meta.page_count):
                page = default_page
            dup = any(x.source_key == src and x.target_key == tgt and x.relation == rel for x in result.relations)
            if not dup:
                result.relations.append(
                    Relation(source_key=src, relation=rel, target_key=tgt, doc_id=meta.doc_id,
                             page_number=page, evidence=str(r.get("evidence", ""))[:300])
                )
