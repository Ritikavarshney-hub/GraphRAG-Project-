"""Consolidate several benchmark QA CSVs into one comparison table (Markdown + chart).

Usage:
  python scripts/summarize_runs.py LABEL=path/to/benchmark_qa_X.csv[@config] ... --out data/results/RESULTS_SUMMARY.md
An '@config' suffix keeps only that configuration from the file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

COLS = [
    ("recall@5", "R@5"), ("mrr", "MRR"), ("keyword_recall", "KW recall"), ("token_f1", "Token F1"),
    ("citation_accuracy", "Cite acc"), ("false_abstention", "False abst"),
    ("judge_correctness", "Judge corr*"), ("judge_faithfulness", "Judge faith*"),
]


def summarize(label: str, df: pd.DataFrame) -> dict:
    ans = df[df.category != "unanswerable"]
    una = df[df.category == "unanswerable"]
    row = {"run": label, "n": len(df)}
    for col, name in COLS:
        row[name] = ans[col].mean() if col in ans else float("nan")
    row["Abstain OK (unans.)"] = una["abstention_correct"].mean() if "abstention_correct" in una else float("nan")
    row["Latency s"] = df["latency_ms"].mean() / 1000
    row["LLM calls"] = df["llm_calls"].mean()
    row["Tokens in/out"] = f"{df['input_tokens'].mean():,.0f} / {df['output_tokens'].mean():,.0f}"
    if "trace" in df:
        row["Graph used"] = f"{df['trace'].str.contains('graph_reason|graph_lookup').sum()}/{len(df)}"
    for cat in ["single_hop", "multi_hop", "relationship", "comparison"]:
        sub = ans[ans.category == cat]
        row[f"KW {cat}"] = sub["keyword_recall"].mean() if len(sub) else float("nan")
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="data/results/RESULTS_SUMMARY.md")
    args = ap.parse_args()
    rows = []
    for spec in args.runs:
        label, _, path = spec.partition("=")
        path, _, cfg = path.partition("@")
        df = pd.read_csv(path)
        if cfg:
            df = df[df.config == cfg]
        rows.append(summarize(label, df))
    table = pd.DataFrame(rows).set_index("run")
    fmt = table.copy()
    for c in fmt.columns:
        if fmt[c].dtype.kind == "f":
            fmt[c] = fmt[c].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
    main_cols = ["n"] + [n for _, n in COLS] + ["Abstain OK (unans.)", "Latency s", "LLM calls", "Tokens in/out", "Graph used"]
    cat_cols = [c for c in fmt.columns if c.startswith("KW ") and c != "KW recall"]
    out = Path(args.out)
    md = ["| run | " + " | ".join(main_cols) + " |", "|---|" + "---|" * len(main_cols)]
    md += ["| " + " | ".join([idx] + [str(r[c]) for c in main_cols]) + " |" for idx, r in fmt.iterrows()]
    md += ["", "Keyword recall by category:", "", "| run | " + " | ".join(cat_cols) + " |", "|---|" + "---|" * len(cat_cols)]
    md += ["| " + " | ".join([idx] + [str(r[c]) for c in cat_cols]) + " |" for idx, r in fmt.iterrows()]
    md += ["", "\\* LLM-judge scores (qwen2.5:3b judging itself) — automated estimates, not ground truth."]
    out.write_text("\n".join(md), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot = table[["KW recall", "Cite acc", "Judge corr*", "False abst"]]
    ax = plot.plot.bar(figsize=(10, 4.5), rot=15, title="GraphMind configurations (answerable questions, qwen2.5:3b)")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out.with_suffix(".png"), dpi=120)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
