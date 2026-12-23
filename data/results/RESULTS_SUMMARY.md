| run | n | R@5 | MRR | KW recall | Token F1 | Cite acc | False abst | Judge corr* | Judge faith* | Abstain OK (unans.) | Latency s | LLM calls | Tokens in/out | Graph used |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| basic | 37 | 0.44 | 0.40 | 0.44 | 0.20 | 0.40 | 0.31 | 0.58 | 0.80 | 1.00 | 1.19 | 1.00 | 1,487 / 38 | 0/37 |
| hybrid | 37 | 0.64 | 0.55 | 0.57 | 0.32 | 0.63 | 0.22 | 0.72 | 0.89 | 1.00 | 4.00 | 1.00 | 1,467 / 37 | 0/37 |
| graphrag | 37 | 0.64 | 0.55 | 0.50 | 0.24 | 0.53 | 0.31 | 0.62 | 0.85 | 1.00 | 4.20 | 1.00 | 2,210 / 51 | 37/37 |
| agentic-v1 | 37 | 0.56 | 0.55 | 0.45 | 0.21 | 0.50 | 0.34 | 0.61 | 0.87 | 1.00 | 11.51 | 5.32 | 4,427 / 358 | 2/37 |
| agentic-v2 (router backstop) | 37 | 0.56 | 0.53 | 0.41 | 0.18 | 0.65 | 0.44 | 0.52 | 0.82 | 1.00 | 14.25 | 5.54 | 4,675 / 371 | 19/37 |
| agentic-v3 (+min top-k, ranked facts) | 37 | 0.59 | 0.55 | 0.44 | 0.20 | 0.42 | 0.47 | 0.50 | 0.91 | 1.00 | 16.60 | 5.46 | 5,547 / 342 | 19/37 |

Keyword recall by category:

| run | KW single_hop | KW multi_hop | KW relationship | KW comparison |
|---|---|---|---|---|
| basic | 0.61 | 0.14 | 0.44 | 0.40 |
| hybrid | 0.68 | 0.07 | 0.88 | 0.60 |
| graphrag | 0.61 | 0.14 | 0.74 | 0.40 |
| agentic-v1 | 0.61 | 0.21 | 0.58 | 0.20 |
| agentic-v2 (router backstop) | 0.61 | 0.00 | 0.42 | 0.40 |
| agentic-v3 (+min top-k, ranked facts) | 0.54 | 0.14 | 0.42 | 0.60 |

\* LLM-judge scores (qwen2.5:3b judging itself) — automated estimates, not ground truth.