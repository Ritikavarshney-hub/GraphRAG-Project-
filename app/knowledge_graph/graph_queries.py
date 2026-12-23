"""Read-side graph queries (all parameterised; no LLM-generated Cypher is ever executed)."""

from __future__ import annotations

from typing import Any

from app.knowledge_graph.neo4j_client import Neo4jClient
from app.knowledge_graph.schema import RELATION_TYPES, normalize_relation
from app.models import GraphFact


def _parse_source(sources: list[str] | None) -> tuple[str | None, int | None]:
    if not sources:
        return None, None
    doc_id, _, page = sources[0].partition("|")
    return doc_id or None, int(page) if page.isdigit() else None


_GENERIC = frozenset("""model models method methods paper papers pre-trained pretrained trained network networks
encoder encoders decoder retriever generator dataset datasets task tasks the and which what does used uses use
difference differences between version versions""".split())


class GraphQueries:
    def __init__(self, client: Neo4jClient) -> None:
        self.client = client

    # ------------------------------------------------------------ entities
    def entity_search(self, query: str, limit: int = 10, entity_type: str | None = None) -> list[dict[str, Any]]:
        """Case-insensitive match on name / aliases (exact first, then by degree).

        Falls back to token-level matching ("RAG's retriever" -> "RAG") when the full phrase matches nothing."""
        import re

        q = re.sub(r"['’]s\b", "", query.strip().lower())
        hits = self._entity_search_exact(q, limit, entity_type)
        if hits:
            return hits
        seen: set[str] = set()
        for tok in sorted(re.findall(r"[a-z0-9][a-z0-9\-]{2,}", q), key=len, reverse=True):
            if tok in _GENERIC:
                continue
            for h in self._entity_search_exact(tok, limit, entity_type):
                if h["key"] not in seen:
                    seen.add(h["key"])
                    hits.append(h)
        return hits[:limit]

    def _entity_search_exact(self, q: str, limit: int, entity_type: str | None) -> list[dict[str, Any]]:
        if not q:
            return []
        return self.client.read(
            """
            MATCH (e:Entity)
            WHERE (toLower(e.name) CONTAINS $q OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) CONTAINS $q)
                   OR ($q CONTAINS toLower(e.name) AND size(e.name) >= 3))
              AND ($etype IS NULL OR e.type = $etype)
            WITH e, CASE WHEN toLower(e.name) = $q OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) = $q)
                         THEN 0 ELSE 1 END AS exact, COUNT { (e)--() } AS degree
            RETURN e.key AS key, e.name AS name, e.type AS type, e.description AS description,
                   e.aliases AS aliases, degree
            ORDER BY exact, degree DESC LIMIT $limit
            """,
            q=q, etype=entity_type, limit=int(limit),
        )

    def link_entities(self, text: str, limit: int = 8) -> list[dict[str, Any]]:
        """Deterministic entity linking: graph entities whose name or alias (>=3 chars)
        occurs as a whole word in ``text``. Longer matches rank first, then by degree."""
        import re

        rows = self.client.read(
            "MATCH (e:Entity) WHERE e.type <> 'Author' "
            "RETURN e.key AS key, e.name AS name, e.type AS type, e.aliases AS aliases, COUNT { (e)--() } AS degree"
        )
        low = text.lower()
        hits = []
        for r in rows:
            names = [r["name"]] + [a for a in (r["aliases"] or []) if a]
            for n in names:
                if n and len(n) >= 3 and re.search(r"(?<![a-z0-9])" + re.escape(n.lower()) + r"(?![a-z0-9])", low):
                    hits.append({**r, "matched": n})
                    break
        hits.sort(key=lambda h: (-len(h["matched"]), -h["degree"]))
        return hits[:limit]

    # ------------------------------------------------------------ relationships
    def relationship_search(
        self, entity: str, relation: str | None = None, direction: str = "both", limit: int = 25
    ) -> list[GraphFact]:
        """1-hop relationships of the best-matching entity, optionally filtered by type."""
        rel = normalize_relation(relation) if relation else None
        if relation and rel not in RELATION_TYPES:
            rel = None
        matches = self.entity_search(entity, limit=1)
        if not matches:
            return []
        key = matches[0]["key"]
        pattern = {"out": "(a)-[r]->(b)", "in": "(a)<-[r]-(b)"}.get(direction, "(a)-[r]-(b)")
        rows = self.client.read(
            f"""
            MATCH {pattern} WHERE a.key = $key AND ($rel IS NULL OR type(r) = $rel)
            RETURN startNode(r).name AS s, startNode(r).type AS st, type(r) AS rel,
                   endNode(r).name AS o, endNode(r).type AS ot, r.sources AS sources, r.evidence AS evidence
            LIMIT $limit
            """,
            key=key, rel=rel, limit=int(limit),
        )
        facts = [self._fact(r) for r in rows]
        # An entity and the paper that proposes it are two views of the same contribution:
        # extractors often attach "uses / evaluated on" facts to the paper node, so include them.
        paper_rows = self.client.read(
            """
            MATCH (p:ResearchPaper)-[:PROPOSES]->(a:Entity {key: $key})
            MATCH (p)-[r]->(b) WHERE b <> a AND type(r) <> 'PROPOSES' AND ($rel IS NULL OR type(r) = $rel)
            RETURN p.name AS s, p.type AS st, type(r) AS rel, b.name AS o, b.type AS ot,
                   r.sources AS sources, r.evidence AS evidence
            LIMIT $limit
            """,
            key=key, rel=rel, limit=int(limit),
        ) if direction != "in" else []
        facts += [self._fact(r) for r in paper_rows if self._fact(r) not in facts]
        return facts[: int(limit)]

    def multi_hop(self, source: str, target: str | None = None, max_hops: int = 3, limit: int = 15) -> list[list[GraphFact]]:
        """Paths from ``source`` (to ``target`` if given) of up to ``max_hops`` edges.

        ``max_hops`` is validated to 1..4 before it is placed in the pattern (bounds cannot be parameters).
        """
        hops = max(1, min(int(max_hops), 4))
        src = self.entity_search(source, limit=1)
        if not src:
            return []
        tgt = self.entity_search(target, limit=1) if target else []
        if tgt and tgt[0]["key"] == src[0]["key"]:
            tgt = []
        if tgt:
            rows = self.client.read(
                f"""
                MATCH (a:Entity {{key: $s}}), (b:Entity {{key: $t}})
                MATCH p = allShortestPaths((a)-[*..{hops}]-(b))
                RETURN [r IN relationships(p) | {{s: startNode(r).name, st: startNode(r).type, rel: type(r),
                        o: endNode(r).name, ot: endNode(r).type, sources: r.sources, evidence: r.evidence}}] AS rels
                LIMIT $limit
                """,
                s=src[0]["key"], t=tgt[0]["key"], limit=int(limit),
            )
        else:
            rows = self.client.read(
                f"""
                MATCH p = (a:Entity {{key: $s}})-[*2..{max(hops, 2)}]-(b:Entity)
                WHERE a <> b AND b.type <> 'Author' AND all(n IN nodes(p) WHERE n.type <> 'Author')
                WITH p, length(p) AS len ORDER BY len LIMIT $limit
                RETURN [r IN relationships(p) | {{s: startNode(r).name, st: startNode(r).type, rel: type(r),
                        o: endNode(r).name, ot: endNode(r).type, sources: r.sources, evidence: r.evidence}}] AS rels
                """,
                s=src[0]["key"], limit=int(limit),
            )
        return [[self._fact(r) for r in row["rels"]] for row in rows]

    # ------------------------------------------------------------ visualisation / stats
    def subgraph(self, limit: int = 200, center: str | None = None) -> dict[str, list[dict[str, Any]]]:
        if center:
            m = self.entity_search(center, limit=1)
            if not m:
                return {"nodes": [], "edges": []}
            rows = self.client.read(
                """
                MATCH (a:Entity {key: $key})-[r]-(b:Entity)
                RETURN a.key AS s, type(r) AS rel, b.key AS o, startNode(r) = a AS forward,
                       a.name AS sn, a.type AS st, b.name AS on, b.type AS ot LIMIT $limit
                """,
                key=m[0]["key"], limit=int(limit),
            )
        else:
            rows = self.client.read(
                """
                MATCH (a:Entity)-[r]->(b:Entity) WHERE type(r) <> 'AUTHORS'
                RETURN a.key AS s, type(r) AS rel, b.key AS o, true AS forward,
                       a.name AS sn, a.type AS st, b.name AS on, b.type AS ot LIMIT $limit
                """,
                limit=int(limit),
            )
        nodes: dict[str, dict] = {}
        edges = []
        for r in rows:
            nodes[r["s"]] = {"id": r["s"], "name": r["sn"], "type": r["st"]}
            nodes[r["o"]] = {"id": r["o"], "name": r["on"], "type": r["ot"]}
            s, o = (r["s"], r["o"]) if r["forward"] else (r["o"], r["s"])
            edges.append({"source": s, "target": o, "relation": r["rel"]})
        return {"nodes": list(nodes.values()), "edges": edges}

    def stats(self) -> dict[str, Any]:
        nodes = self.client.read("MATCH (e:Entity) RETURN e.type AS type, count(*) AS n ORDER BY n DESC")
        rels = self.client.read("MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n ORDER BY n DESC")
        return {"nodes": {r["type"]: r["n"] for r in nodes}, "relationships": {r["type"]: r["n"] for r in rels}}

    @staticmethod
    def _fact(r: dict[str, Any]) -> GraphFact:
        doc_id, page = _parse_source(r.get("sources"))
        return GraphFact(
            subject=r["s"], subject_type=r["st"] or "", relation=r["rel"], object=r["o"], object_type=r["ot"] or "",
            doc_id=doc_id, page_number=page, evidence=r.get("evidence") or None,
        )
