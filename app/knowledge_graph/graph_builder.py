"""Write validated extraction results into Neo4j using parameterised MERGE queries."""

from __future__ import annotations

from app.knowledge_graph.extractor import ExtractionResult
from app.knowledge_graph.neo4j_client import Neo4jClient
from app.knowledge_graph.schema import ENTITY_TYPES, RELATION_TYPES


def _check_label(label: str) -> str:
    if label not in ENTITY_TYPES:
        raise ValueError(f"illegal entity label {label!r}")
    return label


def _check_rel(rel: str) -> str:
    if rel not in RELATION_TYPES:
        raise ValueError(f"illegal relationship type {rel!r}")
    return rel


class GraphBuilder:
    def __init__(self, client: Neo4jClient) -> None:
        self.client = client

    def known_entities(self) -> dict[str, str]:
        """canonical key -> name, used to resolve new mentions against existing nodes."""
        rows = self.client.read(
            "MATCH (e:Entity) WHERE e.type <> 'ResearchPaper' AND e.type <> 'Author' RETURN e.key AS key, e.name AS name"
        )
        return {r["key"]: r["name"] for r in rows}

    def write(self, result: ExtractionResult, doc_id: str, doc_name: str, year: int | None = None) -> dict[str, int]:
        """Upsert entities and relationships. Labels/rel-types are whitelisted; values are parameters."""
        by_type: dict[str, list[dict]] = {}
        for e in result.entities.values():
            by_type.setdefault(_check_label(e.type), []).append(
                {"key": e.key, "name": e.name, "type": e.type, "aliases": e.aliases, "description": e.description}
            )
        for label, rows in by_type.items():
            self.client.write(
                f"""
                UNWIND $rows AS row
                MERGE (e:Entity {{key: row.key}})
                ON CREATE SET e.name = row.name, e.type = row.type, e.description = row.description,
                              e.aliases = row.aliases, e:{label}
                ON MATCH SET e.aliases = [a IN coalesce(e.aliases, []) + row.aliases WHERE a IS NOT NULL | a]
                WITH e, row
                SET e.doc_ids = CASE WHEN $doc_id IN coalesce(e.doc_ids, []) THEN e.doc_ids
                                     ELSE coalesce(e.doc_ids, []) + $doc_id END
                """,
                rows=rows,
                doc_id=doc_id,
            )
        if doc_id:
            self.client.write(
                "MATCH (p:Entity {key: $key}) SET p.doc_id = $doc_id, p.doc_name = $doc_name, p.year = $year",
                key=f"paper:{doc_id}", doc_id=doc_id, doc_name=doc_name, year=year,
            )

        by_rel: dict[str, list[dict]] = {}
        for r in result.relations:
            by_rel.setdefault(_check_rel(r.relation), []).append(
                {"src": r.source_key, "tgt": r.target_key, "source": f"{r.doc_id}|{r.page_number or ''}",
                 "evidence": r.evidence}
            )
        n_rel = 0
        for rel, rows in by_rel.items():
            out = self.client.write(
                f"""
                UNWIND $rows AS row
                MATCH (a:Entity {{key: row.src}}), (b:Entity {{key: row.tgt}})
                MERGE (a)-[r:{rel}]->(b)
                ON CREATE SET r.sources = [row.source], r.evidence = row.evidence
                ON MATCH SET r.sources = CASE WHEN row.source IN r.sources THEN r.sources ELSE r.sources + row.source END
                RETURN count(r) AS n
                """,
                rows=rows,
            )
            n_rel += out[0]["n"] if out else 0
        demoted = self.consolidate_proposes()
        return {"entities": len(result.entities), "relationships": n_rel, "rejected": len(result.rejected),
                "proposes_demoted": demoted}

    def consolidate_proposes(self) -> int:
        """If several papers 'PROPOSE' the same entity, only the earliest paper in the corpus keeps
        PROPOSES (ties: the one whose title mentions the entity); the others become USES."""
        rows = self.client.write(
            """
            MATCH (p:ResearchPaper)-[r:PROPOSES]->(e:Entity)
            WITH e, collect({r: r, p: p, y: coalesce(p.year, 9999),
                             t: CASE WHEN toLower(p.name) CONTAINS toLower(e.name) THEN 0 ELSE 1 END}) AS props
            WHERE size(props) > 1
            WITH e, props, reduce(best = head(props), x IN props |
                 CASE WHEN x.y < best.y OR (x.y = best.y AND x.t < best.t) THEN x ELSE best END) AS keep
            UNWIND props AS x
            WITH e, x, keep WHERE x.r <> keep.r
            WITH x.p AS p, e, x.r AS old
            MERGE (p)-[u:USES]->(e)
            ON CREATE SET u.sources = old.sources, u.evidence = old.evidence
            DELETE old
            RETURN count(*) AS n
            """
        )
        return rows[0]["n"] if rows else 0

    def delete_document(self, doc_id: str) -> None:
        """Remove a document's provenance; drop relationships/entities left without any source."""
        self.client.write(
            """
            MATCH ()-[r]->() WHERE any(s IN r.sources WHERE s STARTS WITH $prefix)
            SET r.sources = [s IN r.sources WHERE NOT s STARTS WITH $prefix]
            WITH r WHERE size(r.sources) = 0 DELETE r
            """,
            prefix=f"{doc_id}|",
        )
        self.client.write("MATCH (p:Entity {key: $key}) DETACH DELETE p", key=f"paper:{doc_id}")
        self.client.write("MATCH (e:Entity) WHERE NOT (e)--() DELETE e")

    def purge_names(self, lowercase_names: set[str]) -> int:
        """Remove entities by (lower-cased) name, e.g. prompt-example leakage found after the fact."""
        rows = self.client.write(
            "MATCH (e:Entity) WHERE toLower(e.name) IN $names DETACH DELETE e RETURN count(*) AS n",
            names=sorted(lowercase_names),
        )
        return rows[0]["n"] if rows else 0

    def clear(self) -> None:
        self.client.write("MATCH (n:Entity) DETACH DELETE n")
