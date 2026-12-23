# GraphMind benchmark report (20261223_155510)

- **dataset**: graphmind_bench_v1 (37 questions)
- **llm**: ollama/qwen2.5:3b
- **judge**: same LLM (qwen2.5:3b) as automated judge
- **embedding**: BAAI/bge-small-en-v1.5
- **reranker**: cross-encoder/ms-marco-MiniLM-L-6-v2
- **k**: 5
- **chunking**: 180 words / 40 overlap
- **graph**: available
- **graph_stats**: {'nodes': {'Model': 44, 'Author': 34, 'Dataset': 11, 'Task': 8, 'Concept': 8, 'ResearchPaper': 5, 'Method': 4, 'Metric': 1}, 'relationships': {'USES': 58, 'AUTHORS': 40, 'PROPOSES': 17, 'EVALUATED_ON': 12, 'RELATED_TO': 9}}
- **date_utc**: 2026-12-23T15:44:16+00:00

## End-to-end QA: deterministic metrics (answerable questions)

| config | precision@5 | recall@5 | mrr | ndcg@5 | keyword_recall | token_f1 | citation_accuracy | false_abstention | n |
|---|---|---|---|---|---|---|---|---|---|
| agentic | 0.175 | 0.589 | 0.549 | 0.521 | 0.438 | 0.201 | 0.422 | 0.469 | 32 |

## End-to-end QA: LLM-judge scores (automated, NOT human-verified)

| config | judge_correctness | judge_faithfulness | judge_unsupported_claim_rate | n |
|---|---|---|---|---|
| agentic | 0.500 | 0.912 | 0.088 | 32 |

## Unanswerable questions: correct abstention rate

| config | abstention_correct | n |
|---|---|---|
| agentic | 1.000 | 5 |

## System performance (all questions; judge calls excluded)

| config | latency_ms | retrieval_latency_ms | llm_calls | input_tokens | output_tokens | n |
|---|---|---|---|---|---|---|
| agentic | 16,602 | 6,729 | 5.5 | 5,547 | 341.9 | 37 |

### Keyword recall by category

| config | comparison | multi_hop | relationship | single_hop |
|---|---|---|---|---|
| agentic | 0.600 | 0.143 | 0.417 | 0.536 |

![qa](chart_qa_20261223_155510.png)
