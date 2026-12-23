"""Add Author nodes + AUTHORS edges for already-graphed documents (no full re-extraction)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.knowledge_graph.extractor import Entity, ExtractionResult, GraphExtractor, Relation, canonical_key  # noqa: E402
from app.services import get_services  # noqa: E402


def main() -> int:
    svc = get_services()
    svc.require_graph()
    ex = GraphExtractor(svc.require_llm())
    for d in svc.doc_store.list_documents():
        authors = ex.extract_authors(svc.doc_store.chunks_for(d["doc_id"]))
        paper_key = f"paper:{d['doc_id']}"
        res = ExtractionResult(entities={paper_key: Entity(key=paper_key, name=d.get("title") or d["doc_name"], type="ResearchPaper")})
        for a in authors:
            k = "author:" + canonical_key(a)
            res.entities[k] = Entity(key=k, name=a, type="Author")
            res.relations.append(Relation(source_key=k, relation="AUTHORS", target_key=paper_key, doc_id=d["doc_id"], page_number=1))
        counts = svc.graph_builder.write(res, d["doc_id"], d["doc_name"], d.get("year"))
        svc.doc_store.update_document(d["doc_id"], authors=authors)
        print(f"{d['doc_name']:32s} authors={authors} -> {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
