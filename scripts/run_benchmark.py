"""Run the GraphMind benchmark.

Examples:
  python scripts/run_benchmark.py --retrieval-only
  python scripts/run_benchmark.py --modes basic hybrid graphrag agentic
  python scripts/run_benchmark.py --limit 5 --no-judge
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agents.pipelines import MODES  # noqa: E402
from app.evaluation.benchmark import BenchmarkRunner, save_rows  # noqa: E402
from app.evaluation.dataset import load_dataset  # noqa: E402
from app.evaluation.report import build_report  # noqa: E402
from app.services import get_services  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/benchmarks/graphmind_bench_v1.json")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--skip-retrieval", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    svc = get_services()
    ds = load_dataset(Path(args.dataset))
    indexed = {d["doc_name"] for d in svc.doc_store.list_documents()}
    missing = set(ds.corpus) - indexed
    if missing:
        print(f"ERROR: benchmark corpus not indexed: {sorted(missing)}. Run scripts/ingest_samples.py first.")
        return 1

    s = svc.settings
    runner = BenchmarkRunner(svc, ds, k=args.k)
    meta = {
        "dataset": f"{ds.name} ({len(ds.questions)} questions)",
        "llm": f"{s.resolved_llm_provider}/{s.llm_model_name}",
        "judge": "disabled" if args.no_judge else f"same LLM ({s.llm_model_name}) as automated judge",
        "embedding": s.embedding_model, "reranker": s.reranker_model, "k": args.k,
        "chunking": f"{s.chunk_size_words} words / {s.chunk_overlap_words} overlap",
        "graph": "available" if svc.graph is not None else f"UNAVAILABLE ({svc.graph_error})",
        "graph_stats": svc.graph.stats() if svc.graph is not None else None,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out_dir = s.results_dir
    retrieval_rows = qa_rows = None
    if not args.skip_retrieval:
        retrieval_rows = runner.run_retrieval()
        p = save_rows(retrieval_rows, out_dir, "benchmark_retrieval", meta)
        print("retrieval results:", p["csv"])
    if not args.retrieval_only:
        def progress(i, total, row):
            print(f"[{i}/{total}] {row['qid']} {row['config']:9s} {row.get('latency_ms', 0) / 1000:6.1f}s "
                  f"abst={row.get('abstained')} kw={row.get('keyword_recall', '-')} judge={row.get('judge_correctness', '-')}",
                  flush=True)

        qa_rows = runner.run_qa(args.modes, judge=not args.no_judge, limit=args.limit, progress=progress)
        p = save_rows(qa_rows, out_dir, "benchmark_qa", meta)
        print("qa results:", p["csv"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report = build_report(retrieval_rows, qa_rows, meta, out_dir, stamp)
    print("report:", report)
    print(report.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
