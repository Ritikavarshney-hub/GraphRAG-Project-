"""Benchmark runner comparing retrieval modes and the four QA configurations.

Two experiment types:
  * retrieval-only: dense / bm25 / hybrid / hybrid_rerank ranked lists vs. gold pages (no LLM, deterministic)
  * end-to-end QA : basic / hybrid / graphrag / agentic answers, scored with deterministic metrics
                    plus an optional LLM judge (reported separately as *automated judge* scores)
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agents.pipelines import MODES, QueryEngine
from app.evaluation.dataset import BenchmarkDataset, BenchmarkQuestion
from app.evaluation.metrics import citation_accuracy, keyword_recall, retrieval_metrics, token_f1
from app.llm.base import LLMClient, track_usage
from app.logging_config import get_logger

log = get_logger(__name__)

JUDGE_SYSTEM = "You are an impartial evaluator of question-answering systems. Reply with one JSON object only."
JUDGE_PROMPT = """Question: {question}
Reference answer: {reference}

System answer: {answer}

Retrieved evidence shown to the system:
{evidence}

Score the system answer:
1. "correctness": 1 if it conveys the key facts of the reference answer, 0.5 if partially, 0 if wrong or missing.
2. "claims": split the system answer into atomic factual claims; for each, "supported" is true only if the
   retrieved evidence above states it.

JSON: {{"correctness": 1, "claims": [{{"claim": "...", "supported": true}}]}}
"""


def judge_answer(llm: LLMClient, q: BenchmarkQuestion, answer: str, passages: list[dict], facts: list[dict]) -> dict[str, Any]:
    ev = [f"- ({p['doc_name']} p.{p['page_number']}) {p['text'][:700]}" for p in passages[:8]]
    ev += [f"- [graph] {f['subject']} -{f['relation']}-> {f['object']}" for f in facts[:10]]
    raw = llm.generate_json(
        JUDGE_PROMPT.format(question=q.question, reference=q.expected_answer, answer=answer, evidence="\n".join(ev) or "(none)"),
        JUDGE_SYSTEM, purpose="judge",
    )
    try:
        corr = float(raw.get("correctness", 0))
    except (TypeError, ValueError):
        corr = 0.0
    corr = min(max(corr, 0.0), 1.0)
    claims = [c for c in raw.get("claims", []) or [] if isinstance(c, dict)]
    supported = sum(1 for c in claims if c.get("supported") is True)
    faith = supported / len(claims) if claims else None
    return {"judge_correctness": corr, "judge_faithfulness": faith,
            "judge_unsupported_claim_rate": (1 - faith) if faith is not None else None, "judge_n_claims": len(claims)}


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


class BenchmarkRunner:
    def __init__(self, services, dataset: BenchmarkDataset, k: int = 5) -> None:
        self.svc = services
        self.ds = dataset
        self.k = k

    # ------------------------------------------------------------ retrieval-only
    def run_retrieval(self, modes=("dense", "bm25", "hybrid", "hybrid_rerank")) -> list[dict[str, Any]]:
        rows = []
        for q in self.ds.questions:
            if q.category == "unanswerable":
                continue
            for mode in modes:
                res = self.svc.retrieval.search(q.question, mode=mode, top_k=self.k)
                ranked = [(r.doc_name, r.page_number) for r in res]
                rows.append({
                    "experiment": "retrieval", "qid": q.id, "category": q.category, "config": mode,
                    "retrieval_latency_ms": round(self.svc.retrieval.last_latency_ms, 1),
                    **retrieval_metrics(ranked, q.gold_pages, self.k),
                    "retrieved": json.dumps(ranked),
                })
        return rows

    # ------------------------------------------------------------ end-to-end
    def run_qa(self, modes=MODES, judge: bool = True, limit: int | None = None, progress=None) -> list[dict[str, Any]]:
        engine = QueryEngine(self.svc)
        llm = self.svc.require_llm()
        s = self.svc.settings
        rows = []
        questions = self.ds.questions[:limit] if limit else self.ds.questions
        total = len(questions) * len(modes)
        n = 0
        for q in questions:
            for mode in modes:
                n += 1
                row: dict[str, Any] = {"experiment": "qa", "qid": q.id, "category": q.category, "config": mode,
                                       "question": q.question}
                t0 = time.perf_counter()
                try:
                    out = engine.answer(q.question, mode)
                except Exception as exc:
                    log.error("benchmark query failed", extra={"qid": q.id, "mode": mode, "error": str(exc)})
                    row.update({"error": str(exc)[:300], "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
                    rows.append(row)
                    continue
                passages, facts = out.get("passages", []), out.get("facts", [])
                ranked = [(p["doc_name"], p["page_number"]) for p in passages]
                cited = [(c["doc_name"], c["page_number"]) for c in out.get("citations", []) if c.get("page_number")]
                usage = out.get("usage", {})
                row.update({
                    "answer": out["answer"], "abstained": bool(out.get("abstained")),
                    "latency_ms": out.get("latency_ms"), "retrieval_latency_ms": out.get("retrieval_latency_ms"),
                    "llm_calls": usage.get("llm_calls", 0), "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "est_cost_usd": _cost(usage, s.llm_input_cost_per_1m, s.llm_output_cost_per_1m),
                    "n_passages": len(passages), "n_graph_facts": len(facts),
                    "tools": json.dumps([t["tool"] for t in out.get("tool_calls", [])]),
                    "trace": json.dumps(out.get("trace", [])),
                    "agent_complexity": (out.get("plan") or {}).get("complexity"),
                    "verifier_decision": (out.get("verification") or {}).get("decision"),
                    "n_citations": len(cited),
                })
                if q.category == "unanswerable":
                    row["abstention_correct"] = float(row["abstained"])
                else:
                    row.update(retrieval_metrics(ranked, q.gold_pages, self.k))
                    row["keyword_recall"] = 0.0 if row["abstained"] else keyword_recall(out["answer"], q.answer_keywords)
                    row["token_f1"] = 0.0 if row["abstained"] else token_f1(out["answer"], q.expected_answer)
                    row["citation_accuracy"] = citation_accuracy(cited, q.gold_pages)
                    row["false_abstention"] = float(row["abstained"])
                    if judge and not row["abstained"]:
                        try:
                            with track_usage():  # judge usage is NOT counted in system cost
                                row.update(judge_answer(llm, q, out["answer"], passages, facts))
                        except Exception as exc:
                            row["judge_error"] = str(exc)[:200]
                    elif judge:
                        row.update({"judge_correctness": 0.0, "judge_faithfulness": None, "judge_unsupported_claim_rate": None})
                rows.append(row)
                if progress:
                    progress(n, total, row)
        return rows


def _cost(usage: dict, cin: float, cout: float) -> float | None:
    if not cin and not cout:
        return None
    return round(usage.get("input_tokens", 0) / 1e6 * cin + usage.get("output_tokens", 0) / 1e6 * cout, 6)


def save_rows(rows: list[dict[str, Any]], out_dir: Path, prefix: str, meta: dict[str, Any]) -> dict[str, Path]:
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _stamp()
    csv_path = out_dir / f"{prefix}_{stamp}.csv"
    json_path = out_dir / f"{prefix}_{stamp}.json"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    json_path.write_text(json.dumps({"meta": meta, "rows": rows}, indent=2, default=str), encoding="utf-8")
    return {"csv": csv_path, "json": json_path}
