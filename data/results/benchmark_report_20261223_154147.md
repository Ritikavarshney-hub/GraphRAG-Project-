# GraphMind benchmark report (20261223_154147)

- **dataset**: graphmind_bench_v1 (37 questions)
- **llm**: ollama/qwen2.5:3b
- **judge**: same LLM (qwen2.5:3b) as automated judge
- **embedding**: BAAI/bge-small-en-v1.5
- **reranker**: cross-encoder/ms-marco-MiniLM-L-6-v2
- **k**: 5
- **chunking**: 180 words / 40 overlap
- **graph**: available
- **graph_stats**: {'nodes': {'Model': 44, 'Author': 34, 'Dataset': 11, 'Task': 8, 'Concept': 8, 'ResearchPaper': 5, 'Method': 4, 'Metric': 1}, 'relationships': {'USES': 58, 'AUTHORS': 40, 'PROPOSES': 17, 'EVALUATED_ON': 12, 'RELATED_TO': 9}}
- **date_utc**: 2026-12-23T15:32:27+00:00

## End-to-end QA: deterministic metrics (answerable questions)

| config | precision@5 | recall@5 | mrr | ndcg@5 | keyword_recall | token_f1 | citation_accuracy | false_abstention | n |
|---|---|---|---|---|---|---|---|---|---|
| agentic | 0.169 | 0.557 | 0.534 | 0.505 | 0.406 | 0.182 | 0.647 | 0.438 | 32 |

## End-to-end QA: LLM-judge scores (automated, NOT human-verified)

| config | judge_correctness | judge_faithfulness | judge_unsupported_claim_rate | n |
|---|---|---|---|---|
| agentic | 0.516 | 0.824 | 0.176 | 32 |

## Unanswerable questions: correct abstention rate

| config | abstention_correct | n |
|---|---|---|
| agentic | 1.000 | 5 |

## System performance (all questions; judge calls excluded)

| config | latency_ms | retrieval_latency_ms | llm_calls | input_tokens | output_tokens | n |
|---|---|---|---|---|---|---|
| agentic | 14,248 | 5,895 | 5.5 | 4,675 | 370.7 | 37 |

### Keyword recall by category

| config | comparison | multi_hop | relationship | single_hop |
|---|---|---|---|---|
| agentic | 0.400 | 0.000 | 0.417 | 0.607 |

![qa](chart_qa_20261223_154147.png)
