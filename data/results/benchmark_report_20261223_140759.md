# GraphMind benchmark report (20261223_140759)

- **dataset**: graphmind_bench_v1 (37 questions)
- **llm**: ollama/qwen2.5:3b
- **judge**: same LLM (qwen2.5:3b) as automated judge
- **embedding**: sentence-transformers/all-MiniLM-L6-v2
- **reranker**: cross-encoder/ms-marco-MiniLM-L-6-v2
- **k**: 5
- **chunking**: 180 words / 40 overlap
- **graph**: available
- **graph_stats**: {'nodes': {}, 'relationships': {}}
- **date_utc**: 2026-12-23T14:06:46+00:00

## Retrieval-only comparison (answerable questions, K=5, page-level relevance)

| config | precision@5 | recall@5 | mrr | ndcg@5 | retrieval_latency_ms | n |
|---|---|---|---|---|---|---|
| dense | 0.094 | 0.354 | 0.302 | 0.282 | 37.769 | 32.000 |
| bm25 | 0.194 | 0.646 | 0.588 | 0.557 | 4.081 | 32.000 |
| hybrid | 0.138 | 0.500 | 0.383 | 0.380 | 32.041 | 32.000 |
| hybrid_rerank | 0.194 | 0.646 | 0.565 | 0.545 | 2,232 | 32.000 |

### Recall@5 by question category

| config | comparison | multi_hop | relationship | single_hop |
|---|---|---|---|---|
| dense | 0.600 | 0.190 | 0.083 | 0.464 |
| bm25 | 0.800 | 0.381 | 0.667 | 0.714 |
| hybrid | 0.600 | 0.286 | 0.333 | 0.643 |
| hybrid_rerank | 0.800 | 0.381 | 0.583 | 0.750 |

![retrieval](chart_retrieval_20261223_140759.png)
