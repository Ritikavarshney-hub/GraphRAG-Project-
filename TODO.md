# GraphMind — running TODO

## Done
- [x] Phase 1 — environment inspection (Py 3.12 venv, no Docker/Java/Gemini key); portable JDK 21 + Neo4j 5.26, Qdrant 1.21 server, Ollama installed under `../tools`
- [x] Phase 2 — PDF validation, cleaning (NFKC, hyphenation), page-preserving sentence chunking, metadata, content-hash dedup, Qdrant indexing
- [x] Phase 3 — BM25, RRF hybrid, cross-encoder rerank; retrieval-only benchmark (MiniLM vs BGE measured, BGE adopted)
- [x] Phase 4 — KG schema/whitelists, LLM extraction w/ validation + normalisation + entity resolution, parameterised Neo4j writes, entity/relationship/multi-hop queries; Neo4j integration test
- [x] Phase 5/6 — LangGraph agent (planner, retrieval, graph, synthesis, verification, finalize) with native tool calling, conditional routing, retry + step limits, tool logs; orchestration tests
- [x] Phase 7 — benchmark dataset (37 q), deterministic metrics, LLM judge, CSV/JSON/Markdown/PNG reports
- [x] Phase 8 — FastAPI endpoints + Streamlit UI

- [x] Local LLM (qwen2.5:3b) pulled; KG built for 5 papers (115 nodes, 136 edges incl. 40 AUTHORS)
- [x] Live end-to-end tests for all 4 modes (tests/test_e2e_live.py) — full suite 55/55 passed
- [x] Full QA benchmark (4 configs × 37 q) + 2 agentic iterations; README §11 filled from CSVs

## Remaining
- [ ] Gemini path: implemented, **untested** (no API key available) — rerun benchmark with it
- [ ] docker-compose.yml: written, not executed (no Docker on dev machine)
- [ ] Agentic mode does not beat hybrid RAG with a 3B model (false abstention 0.47 vs 0.22) — tune verifier strictness / test with stronger LLM on a held-out split
- [ ] RAGAS not integrated (custom LLM judge used)

## Known limitations / ideas
- Gold benchmark annotations are Claude-authored from PDF text, not human-verified
- Judge = same small local LLM as the system (self-evaluation bias); swap in a stronger judge when available
- Cross-encoder rerank ≈2.2 s / query on CPU (20 candidates)
- Known KG extraction errors left as-is (not hand-edited): 'Attention Is All You Need USES BERT', 'Paul G. Allen' as author
- No OCR for scanned PDFs; tables/equations extracted as flat text
