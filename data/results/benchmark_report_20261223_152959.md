# GraphMind benchmark report (20261223_152959)

- **dataset**: graphmind_bench_v1 (37 questions)
- **llm**: ollama/qwen2.5:3b
- **judge**: same LLM (qwen2.5:3b) as automated judge
- **embedding**: BAAI/bge-small-en-v1.5
- **reranker**: cross-encoder/ms-marco-MiniLM-L-6-v2
- **k**: 5
- **chunking**: 180 words / 40 overlap
- **graph**: available
- **graph_stats**: {'nodes': {'Model': 44, 'Author': 34, 'Dataset': 11, 'Task': 8, 'Concept': 8, 'ResearchPaper': 5, 'Method': 4, 'Metric': 1}, 'relationships': {'USES': 58, 'AUTHORS': 40, 'PROPOSES': 17, 'EVALUATED_ON': 12, 'RELATED_TO': 9}}
- **date_utc**: 2026-12-23T15:12:27+00:00

## Retrieval-only comparison (answerable questions, K=5, page-level relevance)

| config | precision@5 | recall@5 | mrr | ndcg@5 | retrieval_latency_ms | n |
|---|---|---|---|---|---|---|
| dense | 0.144 | 0.443 | 0.404 | 0.381 | 52.022 | 32 |
| bm25 | 0.194 | 0.646 | 0.588 | 0.557 | 3.300 | 32 |
| hybrid | 0.163 | 0.557 | 0.474 | 0.458 | 49.616 | 32 |
| hybrid_rerank | 0.194 | 0.641 | 0.551 | 0.542 | 2,233 | 32 |

### Recall@5 by question category

| config | comparison | multi_hop | relationship | single_hop |
|---|---|---|---|---|
| dense | 0.600 | 0.381 | 0.333 | 0.464 |
| bm25 | 0.800 | 0.381 | 0.667 | 0.714 |
| hybrid | 0.800 | 0.333 | 0.500 | 0.607 |
| hybrid_rerank | 0.800 | 0.357 | 0.583 | 0.750 |

![retrieval](chart_retrieval_20261223_152959.png)

## End-to-end QA: deterministic metrics (answerable questions)

| config | precision@5 | recall@5 | mrr | ndcg@5 | keyword_recall | token_f1 | citation_accuracy | false_abstention | n |
|---|---|---|---|---|---|---|---|---|---|
| hybrid | 0.194 | 0.641 | 0.551 | 0.542 | 0.570 | 0.318 | 0.630 | 0.219 | 32 |
| basic | 0.144 | 0.443 | 0.404 | 0.381 | 0.443 | 0.202 | 0.405 | 0.312 | 32 |
| graphrag | 0.194 | 0.641 | 0.551 | 0.542 | 0.497 | 0.241 | 0.528 | 0.312 | 32 |
| agentic | 0.169 | 0.557 | 0.553 | 0.513 | 0.453 | 0.206 | 0.500 | 0.344 | 32 |

## End-to-end QA: LLM-judge scores (automated, NOT human-verified)

| config | judge_correctness | judge_faithfulness | judge_unsupported_claim_rate | n |
|---|---|---|---|---|
| hybrid | 0.719 | 0.887 | 0.113 | 32 |
| basic | 0.578 | 0.805 | 0.195 | 32 |
| graphrag | 0.625 | 0.848 | 0.152 | 32 |
| agentic | 0.609 | 0.873 | 0.127 | 32 |

## Unanswerable questions: correct abstention rate

| config | abstention_correct | n |
|---|---|---|
| hybrid | 1.000 | 5 |
| basic | 1.000 | 5 |
| graphrag | 1.000 | 5 |
| agentic | 1.000 | 5 |

## System performance (all questions; judge calls excluded)

| config | latency_ms | retrieval_latency_ms | llm_calls | input_tokens | output_tokens | n |
|---|---|---|---|---|---|---|
| hybrid | 3,995 | 2,678 | 1.0 | 1,467 | 37.5 | 37 |
| basic | 1,185 | 67.4 | 1.0 | 1,487 | 38.0 | 37 |
| graphrag | 4,201 | 2,729 | 1.0 | 2,210 | 50.6 | 37 |
| agentic | 11,509 | 4,665 | 5.3 | 4,427 | 357.7 | 37 |

### Keyword recall by category

| config | comparison | multi_hop | relationship | single_hop |
|---|---|---|---|---|
| hybrid | 0.600 | 0.071 | 0.875 | 0.679 |
| basic | 0.400 | 0.143 | 0.444 | 0.607 |
| graphrag | 0.400 | 0.143 | 0.736 | 0.607 |
| agentic | 0.200 | 0.214 | 0.583 | 0.607 |

![qa](chart_qa_20261223_152959.png)
