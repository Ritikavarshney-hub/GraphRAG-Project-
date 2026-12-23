"""Ingest every PDF in data/sample_papers (optionally building the knowledge graph).

Usage:  python scripts/ingest_samples.py [--graph] [--dir PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services import get_services  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parents[1] / "data" / "sample_papers"))
    ap.add_argument("--graph", action="store_true", help="also run LLM entity extraction into Neo4j")
    ap.add_argument("--rebuild-graph", action="store_true", help="clear Neo4j and re-extract the graph for all documents")
    args = ap.parse_args()
    svc = get_services()
    print("status:", svc.status())
    if args.rebuild_graph:
        svc.require_graph()
        svc.graph_builder.clear()
        for d in svc.doc_store.list_documents():
            svc.doc_store.update_document(d["doc_id"], graph_status="not_built")
        args.graph = True
    hook = svc.build_graph_for if args.graph else None
    for pdf in sorted(Path(args.dir).glob("*.pdf")):
        res = svc.pipeline.ingest_path(pdf, graph_hook=hook)
        print(f"{pdf.name:35s} {res.status:9s} pages={res.n_pages:3d} chunks={res.n_chunks:4d} "
              f"graph={res.graph_status} {res.graph_detail or ''} {res.seconds:.1f}s")
        if args.graph and res.status == "duplicate" and res.graph_status != "built":
            detail = svc.build_graph_for_doc_id(res.doc_id)
            print(f"{'':35s} graph built for existing doc: {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
