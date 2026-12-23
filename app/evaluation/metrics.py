"""Evaluation metrics.

Retrieval metrics (deterministic, binary relevance)
----------------------------------------------------
A retrieved passage is *relevant* if its (document, page) pair is in the question's gold set
``relevant_pages``. The ranked list is first de-duplicated at (document, page) level, so two
chunks of the same relevant page count once.

* Precision@K = |relevant in top-K| / K
* Recall@K    = |distinct gold pages found in top-K| / |gold pages|
* MRR         = 1 / rank of first relevant item (0 if none)
* nDCG@K      = DCG@K / IDCG@K, DCG = sum rel_i / log2(i + 1), binary rel_i

Answer metrics
--------------
* ``keyword_recall`` (deterministic): fraction of the gold ``answer_keywords`` that appear in the answer
  (case-insensitive; a keyword may list alternatives separated by "|").
* ``token_f1`` (deterministic): SQuAD-style token F1 between answer and expected answer.
* ``citation_accuracy`` (deterministic): fraction of cited sources whose (document, page) is in the gold set.
* ``abstention_correct`` (deterministic): for unanswerable questions, did the system abstain?
* ``judge_correctness`` / ``faithfulness`` / ``unsupported_claim_rate``: produced by an LLM judge
  (see benchmark.py) and always reported as *automated judge scores*, not ground truth.
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Iterable, Sequence

Page = tuple[str, int]  # (doc_name, page_number)


def dedupe_pages(ranked: Sequence[Page]) -> list[Page]:
    return list(dict.fromkeys(ranked))


def precision_at_k(ranked: Sequence[Page], gold: set[Page], k: int) -> float:
    if k <= 0:
        return 0.0
    top = dedupe_pages(ranked)[:k]
    return sum(1 for p in top if p in gold) / k


def recall_at_k(ranked: Sequence[Page], gold: set[Page], k: int) -> float:
    if not gold:
        return 0.0
    top = dedupe_pages(ranked)[:k]
    return len({p for p in top if p in gold}) / len(gold)


def mrr(ranked: Sequence[Page], gold: set[Page]) -> float:
    for i, p in enumerate(dedupe_pages(ranked), start=1):
        if p in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[Page], gold: set[Page], k: int) -> float:
    top = dedupe_pages(ranked)[:k]
    dcg = sum(1.0 / math.log2(i + 1) for i, p in enumerate(top, start=1) if p in gold)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_metrics(ranked: Sequence[Page], gold: set[Page], k: int) -> dict[str, float]:
    return {
        f"precision@{k}": precision_at_k(ranked, gold, k),
        f"recall@{k}": recall_at_k(ranked, gold, k),
        "mrr": mrr(ranked, gold),
        f"ndcg@{k}": ndcg_at_k(ranked, gold, k),
    }


# ------------------------------------------------------------------ answers
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\[g?\d+\]", " ", s)  # drop citation markers
    s = "".join(ch if ch not in set(string.punctuation) - {".", "%"} else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)  # keep decimal points
    return " ".join(s.split())


def token_f1(prediction: str, reference: str) -> float:
    p, r = normalize_answer(prediction).split(), normalize_answer(reference).split()
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(r)
    return 2 * prec * rec / (prec + rec)


def keyword_recall(answer: str, keywords: Iterable[str]) -> float:
    kws = [k for k in keywords if k.strip()]
    if not kws:
        return 0.0
    norm = " " + normalize_answer(answer) + " "
    hits = 0
    for kw in kws:
        alts = [normalize_answer(a) for a in kw.split("|")]
        if any(a and f" {a} " in norm or (a and a in norm and not a.isalpha()) for a in alts):
            hits += 1
    return hits / len(kws)


def citation_accuracy(cited: Sequence[Page], gold: set[Page]) -> float | None:
    """Fraction of citations pointing at a gold (document, page). None if nothing was cited."""
    if not cited:
        return None
    return sum(1 for c in cited if c in gold) / len(cited)
