"""Aggregate benchmark rows into comparison tables (Markdown) and charts (PNG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

RETRIEVAL_COLS = ["precision@5", "recall@5", "mrr", "ndcg@5"]
ANSWER_COLS = ["keyword_recall", "token_f1", "citation_accuracy", "false_abstention"]
JUDGE_COLS = ["judge_correctness", "judge_faithfulness", "judge_unsupported_claim_rate"]
PERF_COLS = ["latency_ms", "retrieval_latency_ms", "llm_calls", "input_tokens", "output_tokens"]
CONFIG_ORDER = ["dense", "bm25", "basic", "hybrid", "hybrid_rerank", "graphrag", "agentic"]


def _order(df: pd.DataFrame) -> pd.DataFrame:
    idx = sorted(df.index, key=lambda c: CONFIG_ORDER.index(c) if c in CONFIG_ORDER else 99)
    return df.loc[idx]


def summarize(df: pd.DataFrame, cols: list[str], by: str = "config") -> pd.DataFrame:
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return pd.DataFrame()
    out = df.groupby(by)[cols].mean(numeric_only=True)
    out["n"] = df.groupby(by).size()
    return _order(out) if by == "config" else out


def to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    if df.empty:
        return "_no data_"
    df = df.copy()
    cols = ["config"] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        vals = []
        for col, v in zip(df.columns, row.values):
            if col == "n":
                vals.append(str(int(v)))
            elif isinstance(v, float):
                vals.append("—" if pd.isna(v) else (f"{v:.{digits}f}" if abs(v) < 1000 else f"{v:,.0f}"))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(lines)


def build_report(retrieval_rows: list[dict] | None, qa_rows: list[dict] | None, meta: dict[str, Any], out_dir: Path, stamp: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    md = [f"# GraphMind benchmark report ({stamp})", ""]
    md += [f"- **{k}**: {v}" for k, v in meta.items()]
    md.append("")

    if retrieval_rows:
        rdf = pd.DataFrame(retrieval_rows)
        tab = summarize(rdf, RETRIEVAL_COLS + ["retrieval_latency_ms"])
        md += ["## Retrieval-only comparison (answerable questions, K=5, page-level relevance)", "", to_markdown(tab), ""]
        md += ["### Recall@5 by question category", "", to_markdown(rdf.pivot_table(index="config", columns="category", values="recall@5", aggfunc="mean").pipe(_order)), ""]
        ax = tab[[c for c in RETRIEVAL_COLS if c in tab]].plot.bar(figsize=(8, 4), rot=0, title="Retrieval quality by mode (K=5)")
        ax.set_ylim(0, 1)
        ax.set_ylabel("score")
        plt.tight_layout()
        plt.savefig(out_dir / f"chart_retrieval_{stamp}.png", dpi=120)
        plt.close()
        md += [f"![retrieval](chart_retrieval_{stamp}.png)", ""]

    if qa_rows:
        qdf = pd.DataFrame(qa_rows)
        ans = qdf[qdf["category"] != "unanswerable"]
        una = qdf[qdf["category"] == "unanswerable"]
        md += ["## End-to-end QA: deterministic metrics (answerable questions)", "",
               to_markdown(summarize(ans, RETRIEVAL_COLS + ANSWER_COLS)), ""]
        md += ["## End-to-end QA: LLM-judge scores (automated, NOT human-verified)", "",
               to_markdown(summarize(ans, JUDGE_COLS)), ""]
        if not una.empty and "abstention_correct" in una:
            md += ["## Unanswerable questions: correct abstention rate", "", to_markdown(summarize(una, ["abstention_correct"])), ""]
        md += ["## System performance (all questions; judge calls excluded)", "", to_markdown(summarize(qdf, PERF_COLS + ["est_cost_usd"]), 1), ""]
        if "keyword_recall" in ans:
            md += ["### Keyword recall by category", "",
                   to_markdown(ans.pivot_table(index="config", columns="category", values="keyword_recall", aggfunc="mean").pipe(_order)), ""]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        qual = summarize(ans, ["keyword_recall", "citation_accuracy", "judge_correctness", "judge_faithfulness"])
        qual.drop(columns="n").plot.bar(ax=axes[0], rot=0, title="Answer quality (answerable)")
        axes[0].set_ylim(0, 1)
        perf = summarize(qdf, ["latency_ms"])
        (perf["latency_ms"] / 1000).plot.bar(ax=axes[1], rot=0, title="Mean end-to-end latency (s)", color="#888")
        plt.tight_layout()
        plt.savefig(out_dir / f"chart_qa_{stamp}.png", dpi=120)
        plt.close()
        md += [f"![qa](chart_qa_{stamp}.png)", ""]

    path = out_dir / f"benchmark_report_{stamp}.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path
