"""Download a small public corpus of arXiv papers used for the demo and the benchmark.

The benchmark gold page references are tied to these exact arXiv versions.
Usage:  python scripts/download_sample_papers.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "sample_papers"

PAPERS = {
    "attention_is_all_you_need.pdf": "https://arxiv.org/pdf/1706.03762v7",
    "bert.pdf": "https://arxiv.org/pdf/1810.04805v2",
    "roberta.pdf": "https://arxiv.org/pdf/1907.11692v1",
    "dpr.pdf": "https://arxiv.org/pdf/2004.04906v3",
    "rag.pdf": "https://arxiv.org/pdf/2005.11401v4",
}


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    for name, url in PAPERS.items():
        target = DEST / name
        if target.exists() and target.stat().st_size > 10_000:
            print(f"exists  {name}")
            continue
        print(f"fetch   {url} -> {name}")
        req = urllib.request.Request(url, headers={"User-Agent": "graphmind-demo/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if not data.startswith(b"%PDF"):
            print(f"ERROR: {url} did not return a PDF", file=sys.stderr)
            return 1
        target.write_bytes(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
