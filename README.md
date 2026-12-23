# GraphMind — Agentic GraphRAG Intelligence System

GraphMind is a research-paper assistant: upload PDFs, then ask questions that span several papers.
It combines **hybrid retrieval** (dense + BM25 + RRF + cross-encoder reranking), a **Neo4j knowledge
graph** extracted by an LLM, and a **LangGraph agent** that plans, selects tools through native
function calling, reasons over the graph, writes cited answers, verifies them and abstains when the
evidence is insufficient. An evaluation harness compares four configurations on a 37-question benchmark.

> **Honesty notes.** All numbers below come from runs in this repository (`data/results/`).
> The benchmark gold labels were written by an AI assistant from the PDF text and spot-checked by text
> search. They are **not human-verified**. "Judge" scores come from an LLM judge (the same small local
> model) and are **automated estimates, not ground truth**. The development machine had **no Gemini API
> key**, so every LLM result uses a local `qwen2.5:3b` via Ollama. The Gemini client is implemented but
> has **not been exercised**.

---

## 1. Problem statement

Questions about research literature are often *multi-hop* ("RAG's retriever is initialised from which
model, and what encoders does that model use?") or *relational* ("what does RoBERTa improve on?").
Plain vector RAG retrieves passages that look similar to the question, but it cannot follow
entity-to-entity links across papers, rarely says where a claim came from, and tends to answer even
when nothing relevant was retrieved. GraphMind addresses these gaps as follows:
- It indexes passages with page-level provenance, for both lexical and semantic matching.
- It builds an explicit entity/relation graph across papers.
- An agent decides when graph traversal is worth it.
- Every answer sentence must be grounded in a citation, and is checked against the evidence.

## 2. Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        U[PDF upload] --> V[Validate<br/>size / header / encryption / text]
        V --> X[PyMuPDF text per page<br/>NFKC + de-hyphenation]
        X --> C[Sentence-aware chunker<br/>page-preserving, overlap]
        C --> E[BGE-small embeddings]
        E --> Q[(Qdrant)]
        C --> S[(Chunk store / BM25 corpus)]
        C --> KX[LLM entity & relation<br/>extraction, JSON]
        KX --> KV[Validate schema<br/>normalise + resolve entities]
        KV --> N[(Neo4j)]
    end
    subgraph Retrieval
        Q --> D[dense_search]
        S --> B[bm25_search]
        D & B --> R[RRF hybrid_search]
        R --> RR[Cross-encoder rerank]
        N --> GQ[entity / relationship /<br/>multi-hop queries]
    end
    subgraph Agent [LangGraph agent]
        P[Planner] --> RT[Retrieval node<br/>LLM picks tools]
        RT -->|complex & needs graph| G[Graph node<br/>LLM picks graph tools]
        RT -->|simple| SY
        G --> SY[Synthesizer<br/>cited answer]
        SY --> VF[Verifier<br/>citations + claim support]
        VF -->|unsupported & retries left| RT
        VF --> F[Finalize / abstain]
    end
    RR -.tools.-> RT
    GQ -.tools.-> G
    API[FastAPI] --> Agent
    UI[Streamlit] --> API
```

## 3. Technology stack

| Concern | Choice |
|---|---|
| Language | Python 3.12 (3.11+ supported) |
| LLM | **Gemini** (`google-genai`, configured through `GEMINI_API_KEY`), or a **local Ollama** model (`qwen2.5:3b`) when no key is set. Both use native function calling. |
| Agent orchestration | LangGraph `StateGraph` with conditional edges |
| Embeddings | Sentence-Transformers `BAAI/bge-small-en-v1.5` (CPU). Chosen over `all-MiniLM-L6-v2` on measured retrieval results (see §9). |
| Vector DB | Qdrant 1.21 (server, or embedded local mode) |
| Knowledge graph | Neo4j 5.26 Community |
| Sparse retrieval | `rank-bm25` (Okapi) |
| Hybrid | Reciprocal Rank Fusion (k = 60) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| PDF | PyMuPDF |
| API / UI | FastAPI / Streamlit (+ pyvis graph view) |
| Evaluation | Custom metrics (pandas, matplotlib). RAGAS was not added: the custom judge covers faithfulness, and the extra dependency was not justified. |
| Tests | pytest |

## 4. Project structure

```
graphmind/
  app/
    main.py                  FastAPI app (lifespan warms models)
    services.py              dependency container; reports unavailable services explicitly
    models.py                shared domain models (Chunk, RetrievedChunk, GraphFact, ToolCallLog)
    logging_config.py        JSON logs with secret redaction
    api/        routes.py, schemas.py
    ingestion/  pdf_loader.py, chunker.py, metadata.py, pipeline.py, store.py
    retrieval/  dense.py, sparse.py, hybrid.py, reranker.py, embeddings.py, vector_store.py, service.py
    knowledge_graph/ schema.py, extractor.py, graph_builder.py, neo4j_client.py, graph_queries.py
    agents/     state.py, planner.py, retrieval_agent.py, graph_agent.py, synthesizer.py,
                verifier.py, workflow.py, tools.py, pipelines.py (4 benchmark configurations)
    llm/        base.py (interface, retries, usage tracking), gemini.py, ollama.py, factory.py
    evaluation/ dataset.py, metrics.py, benchmark.py, report.py
    ui/         dashboard.py
    config/     settings.py
  tests/        unit, API, Neo4j integration and live end-to-end tests
  scripts/      start_services.ps1, download_sample_papers.py, ingest_samples.py, run_benchmark.py
  data/         benchmarks/ (gold set), results/ (CSV/JSON/MD/PNG), uploads/ (git-ignored)
```

Structural additions beyond the requested layout, each with a reason:
- `llm/`: provider abstraction.
- `services.py`: wiring.
- `retrieval/vector_store.py` and `retrieval/embeddings.py`.
- `ingestion/store.py`: the BM25 corpus and document registry.
- `knowledge_graph/schema.py`: whitelists.
- `agents/pipelines.py`: the four configurations.

## 5. Installation

```powershell
# Python env (CPU-only torch keeps the install small)
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env        # then set NEO4J_PASSWORD (and GEMINI_API_KEY if you have one)
```

Infrastructure: choose one of the following.
- **Docker:** `docker compose --env-file .env up -d`. Add `--profile local-llm` for Ollama. This path was not tested on the dev machine, which had no Docker.
- **Native, no admin rights (the path used during development):** download into `..\tools\`
  - Temurin JDK 21 (zip)
  - `neo4j-community-5.26.0-windows.zip`
  - `qdrant-x86_64-pc-windows-msvc.zip`
  - `ollama-windows-amd64.zip`

  Then:
  ```powershell
  ..\tools\neo4j-community-5.26.0\bin\neo4j-admin dbms set-initial-password <NEO4J_PASSWORD>   # JAVA_HOME = JDK 21
  powershell -ExecutionPolicy Bypass -File scripts\start_services.ps1
  ..\tools\ollama\ollama.exe pull qwen2.5:3b        # only needed without a Gemini key
  ```
- **Without a Qdrant server:** set `QDRANT_URL=` (empty) to use embedded local mode. Only one process can open it at a time.

## 6. Environment configuration

Every setting lives in `app/config/settings.py` and can be overridden through `.env`; see `.env.example`.
The most important ones:

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `auto` (Gemini if a key is set, else Ollama), `gemini` or `ollama` |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Gemini credentials and model |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | local model |
| `QDRANT_URL` | server URL; leave empty for embedded mode |
| `NEO4J_URI/USER/PASSWORD` | graph database |
| `CHUNK_SIZE_WORDS`, `CHUNK_OVERLAP_WORDS`, `TOP_K`, `CANDIDATE_K` | ingestion and retrieval |
| `LLM_INPUT_COST_PER_1M`, `LLM_OUTPUT_COST_PER_1M` | pricing for cost estimates (0 = not configured) |

Secrets are `SecretStr` and never logged. Log lines pass through a redaction filter. `.env`, uploads
and indexes are git-ignored.

## 7. Running

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_services.ps1        # Neo4j, Qdrant, Ollama
.venv\Scripts\python scripts\download_sample_papers.py                     # 5 public arXiv papers
.venv\Scripts\python scripts\ingest_samples.py --graph                     # index + build the KG
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000  # API (docs at /docs)
.venv\Scripts\python -m streamlit run app\ui\dashboard.py                  # UI
.venv\Scripts\python scripts\run_benchmark.py                              # full benchmark
.venv\Scripts\python -m pytest                                             # tests
```

API: `POST /documents/upload`, `GET /documents`, `POST /query`, `GET /graph`, `POST /evaluate`
(plus `GET /evaluate/{job}`), `GET /health`. Extras: `GET /retrieve`, `POST /documents/{id}/graph`,
`DELETE /documents/{id}`.

## 8. Agent workflow

| Node | What it really does |
|---|---|
| **planner** | One LLM JSON call returns complexity (simple/complex), question type, `needs_graph`, sub-questions and key entities. If the output cannot be parsed, a heuristic plan is used and labelled `source: "fallback"`. A *router backstop* upgrades "simple" to complex when lexical complexity cues are present, and notes this in the plan. |
| **retrieve** | The LLM receives `vector_search`, `bm25_search` and `hybrid_search` as **function declarations** and emits tool calls, which the code executes. Results are interleaved per sub-question and de-duplicated. Two cases add searches the LLM did not choose, each logged: a sub-question the LLM did not search gets a `hybrid_search` (`selected_by: "plan_coverage"`), and if the LLM emits no valid call a `hybrid_search` runs (`selected_by: "fallback"`). On a retry the prompt contains the unsupported claims and the queries already tried. A repeated query is replaced by the unsupported claim text (`retry_claim`). |
| **graph_reason** | Runs only for *complex* questions when the planner asks for the graph **and** Neo4j is up. The LLM chooses among `graph_entity_search`, `graph_relationship_search` and `graph_multi_hop_search`. |
| **synthesize** | Writes an answer only from numbered passages `[n]` and graph facts `[Gn]`, with one citation per sentence, or replies `INSUFFICIENT_EVIDENCE`. |
| **verify** | Deterministic checks first: citation ids must be valid and sentences must be cited. Then an LLM claim-support check against the cited evidence; uncited claims are checked against all evidence, and if supported get citations attached post hoc (`attributions`). The decision is one of `accept`, `accept_with_removals` (unsupported sentences are dropped), `retry` (back to retrieve, bounded by `AGENT_MAX_RETRIEVAL_RETRIES`) or `abstain`. |
| **finalize** | Resolves citations to document and page, or returns an abstention. |

Guards: `AGENT_MAX_STEPS` caps node executions, and the LangGraph recursion limit is also set. Every
tool call is logged with node, arguments, the LLM's stated reason, selector (llm/fallback/pipeline),
result count, latency and error. The UI shows this log.

The **four benchmarked configurations** live in `app/agents/pipelines.py`:

| Config | Retrieval | Graph | LLM calls |
|---|---|---|---|
| `basic` | dense top-5 | — | 1 |
| `hybrid` | dense + BM25 → RRF → rerank top-5 | — | 1 |
| `graphrag` | hybrid | deterministic entity linking → 1-hop relations + multi-hop path between the two best-linked entities | 1 |
| `agentic` | LLM-selected tools (≥ TOP_K passages per call) + plan-coverage searches | LLM-selected graph tools (complex questions only; facts ranked, capped at 8) | 4–9 |

## 9. Knowledge graph schema

Every node carries the label `:Entity` (key: `key`, unique constraint) plus one type label:
`ResearchPaper, Author, Method, Model, Dataset, Concept, Metric, Task`.

| Relation | Allowed source → target |
|---|---|
| PROPOSES | ResearchPaper → Method/Model/Dataset/Metric/Concept/Task |
| USES | ResearchPaper/Method/Model → Method/Model/Dataset/Concept/Metric |
| EVALUATED_ON | ResearchPaper/Method/Model → Dataset/Task/Metric |
| IMPROVES | ResearchPaper/Method/Model → Method/Model/Task/Metric |
| CITES | ResearchPaper → ResearchPaper |
| AUTHORS | Author → ResearchPaper |
| RELATED_TO | any (non-Author) → any (non-Author) |

Extraction pipeline:
1. The LLM receives windows of the paper (with `[Page N]` markers, at most 8 calls per document) and returns JSON.
2. Types and relations are normalised through alias tables.
3. Patterns outside the schema are either downgraded to `RELATED_TO` or rejected, and rejections are recorded.
4. Self-loops and out-of-range pages are rejected.
5. Entities are resolved by canonical key, acronym/alias and fuzzy match (≥ 0.92, names of 6+ characters only), against both the current batch and nodes already in Neo4j.

Edges store `sources: ["doc_id|page"]` and an evidence quote, so graph facts can be cited.
**No LLM-generated Cypher is ever executed.** All queries are fixed and parameterised. Labels,
relationship types and hop bounds are interpolated only after whitelist or integer validation.

## 10. Evaluation methodology

- **Dataset:** `data/benchmarks/graphmind_bench_v1.json` holds 37 questions over 5 arXiv papers (Transformer, BERT, RoBERTa, DPR, RAG): 14 single-hop, 7 multi-hop, 6 relationship, 5 comparison and 5 unanswerable. Each question has an expected answer, answer keywords, relevant documents, gold pages and supporting snippets. The generator is `scripts/_build_dataset.py`, so the gold data is reviewable.
- **Retrieval metrics** are deterministic, with binary relevance. A retrieved chunk is relevant if its (document, page) is in the gold set, and the list is de-duplicated by page before computing P@5, R@5, MRR and nDCG@5. Formulas are in `app/evaluation/metrics.py`.
- **Answer metrics:**
  - Deterministic: keyword recall (gold keywords present), token F1 against the expected answer, citation accuracy (cited (document, page) pairs that are gold), false-abstention rate, and correct-abstention rate on unanswerable questions.
  - LLM judge (automated): correctness on a 0/0.5/1 scale, faithfulness (fraction of atomic claims supported by the retrieved evidence), and unsupported-claim rate.
- **Performance:** end-to-end latency, retrieval latency, LLM calls, input/output tokens, and estimated cost (only when pricing is configured; local inference is reported as "—").

## 11. Benchmark results (actual runs)

All runs used the 5 papers and 37 questions, `qwen2.5:3b` via Ollama (GPU-offloaded on an RTX 3050 laptop
GPU) and the same model as judge. Raw per-question data is in `data/results/benchmark_*.csv|json`. The
consolidated table was generated by `scripts/summarize_runs.py` and is saved as
`data/results/RESULTS_SUMMARY.md|png`.

### 11.1 Retrieval only (32 answerable questions, K = 5, page-level relevance, no LLM)

| Mode | P@5 | R@5 | MRR | nDCG@5 | Latency (CPU) |
|---|---|---|---|---|---|
| dense (BGE-small) | 0.144 | 0.443 | 0.404 | 0.381 | 52 ms |
| BM25 | 0.194 | **0.646** | **0.588** | **0.557** | 3 ms |
| hybrid (RRF) | 0.163 | 0.557 | 0.474 | 0.458 | 50 ms |
| hybrid + cross-encoder rerank | 0.194 | 0.641 | 0.551 | 0.542 | 2.2 s |

I also measured the embedding-model choice:
- With `all-MiniLM-L6-v2`, dense R@5 was 0.354 and MRR 0.302, and hybrid R@5 was 0.500 (`benchmark_report_20261223_140759.md`).
- Switching to `bge-small-en-v1.5` raised dense R@5 to 0.443 and hybrid R@5 to 0.557, so BGE became the default.

On this corpus, which is dense in exact numbers and names, **BM25 is as strong as hybrid+rerank**. Reranking
mainly repairs RRF's dilution of BM25 by the weaker dense list, at a cost of about 2 s of CPU per query.

### 11.2 End-to-end QA (37 questions: 32 answerable, 5 unanswerable)

| Config | R@5 | KW recall | Token F1 | Citation acc. | False abstention | Judge correctness* | Judge faithfulness* | Unanswerable correctly abstained | Latency | LLM calls / q | Tokens in / out | Graph used |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| basic | 0.44 | 0.44 | 0.20 | 0.40 | 0.31 | 0.58 | 0.80 | 5/5 | 1.2 s | 1.0 | 1,487 / 38 | 0/37 |
| **hybrid** | **0.64** | **0.57** | **0.32** | 0.63 | **0.22** | **0.72** | 0.89 | 5/5 | 4.0 s | 1.0 | 1,467 / 37 | 0/37 |
| graphrag | 0.64 | 0.50 | 0.24 | 0.53 | 0.31 | 0.62 | 0.85 | 5/5 | 4.2 s | 1.0 | 2,210 / 51 | 37/37 |
| agentic v1 | 0.56 | 0.45 | 0.21 | 0.50 | 0.34 | 0.61 | 0.87 | 5/5 | 11.5 s | 5.3 | 4,427 / 358 | 2/37 |
| agentic v2 (router backstop) | 0.56 | 0.41 | 0.18 | **0.65** | 0.44 | 0.52 | 0.82 | 5/5 | 14.3 s | 5.5 | 4,675 / 371 | 19/37 |
| agentic v3 (current code) | 0.59 | 0.44 | 0.20 | 0.42 | 0.47 | 0.50 | **0.91** | 5/5 | 16.6 s | 5.5 | 5,547 / 342 | 19/37 |

\* LLM-judge scores come from the same 3B model and are automated estimates, not ground truth. On
inspection the judge is lenient: several answers scored 1.0 even though they lacked the gold keyword. Cost is
"—" because local inference has no configured price.

Keyword recall by category:

| Config | single-hop | multi-hop | relationship | comparison |
|---|---|---|---|---|
| basic | 0.61 | 0.14 | 0.44 | 0.40 |
| hybrid | 0.68 | 0.07 | 0.88 | 0.60 |
| graphrag | 0.61 | 0.14 | 0.74 | 0.40 |
| agentic v1 | 0.61 | 0.21 | 0.58 | 0.20 |
| agentic v2 | 0.61 | 0.00 | 0.42 | 0.40 |
| agentic v3 | 0.54 | 0.14 | 0.42 | 0.60 |

![summary](data/results/RESULTS_SUMMARY.png)

### 11.3 What the numbers say

1. **Hybrid retrieval clearly beats dense-only RAG.** R@5 rises from 0.44 to 0.64, keyword recall from 0.44 to 0.57 and citation accuracy from 0.40 to 0.63.
2. **With a 3B local model, adding graph facts (graphrag) or agentic control did not improve answer quality over hybrid RAG.** It did add latency: 4 s for hybrid against 11–17 s for agentic. I am not claiming a GraphRAG or agentic improvement; these runs do not support one.
3. **The agent iterations fixed the mechanics but not quality.**
   - v1: the 3B planner labelled 35 of 37 questions "simple", so the graph was used twice.
   - v2: a lexical router backstop routed 20 questions as complex, and the graph was used 19 times.
   - v3: the agent can no longer retrieve fewer passages than the baselines, and graph facts are ranked and capped.

   Across these versions the agent became *more conservative*: false abstention went from 0.34 to 0.47. Multi-hop questions remain the weakest category for every configuration (keyword recall ≤ 0.21).
4. **Abstention works.** Every configuration abstained on all 5 unanswerable questions. None of them invented an answer.
5. **Caveat on tuning.** The agent changes in v2 and v3 were made after looking at results on this same 37-question set, and there is no held-out split. Treat v2 and v3 as development runs.

My hypothesis, untested here: the agent's extra steps (planning, tool choice, verification) depend heavily on
instruction following, which is where a 3B model is weakest. Re-running `scripts/run_benchmark.py` with a
Gemini key requires only `.env` changes. It is the obvious next experiment.

## 12. Demonstration walkthrough

1. Start the services and the API/UI (§7), then open the Streamlit app (http://localhost:8501).
2. **Documents:** upload a PDF. Ingestion reports pages, chunks and timing. With "Build knowledge graph" on, the status goes `queued → building → built`. Uploading the same file again returns `duplicate`.
3. **Retrieval inspector:** run "DPR top-20 accuracy on Natural Questions compared with BM25" to see dense, BM25, hybrid and reranked lists side by side, with per-stage scores.
4. **Research chat, `agentic`:** ask "What is the difference between RAG-Sequence and RAG-Token?".
   - The *Tool calls* tab shows the plan (complex, upgraded by the router), the LLM-chosen `hybrid_search` and `graph_multi_hop_search`, a verifier-triggered retry with a `retry_claim` query, and the final cited answer.
   - In the live run recorded for this README, the answer cited `rag.pdf` p.3, the gold page.
5. **Unanswerable:** "What accuracy does GPT-4 achieve on MMLU according to these papers?" returns an abstention with no citations.
6. **Knowledge graph:** center on `DPR` or `BERT`. Cross-paper links come from USES edges and shared authors (Karpukhin, Lewis, Yih, Chen across DPR and RAG).
7. **Evaluation:** browse the reports and charts, or start a retrieval-only job (≈2 min, no LLM).

## 13. Implemented vs. incomplete

| Area | Status |
|---|---|
| PDF validation, extraction, cleaning, page-preserving chunking, metadata, dedup | ✅ tested |
| Qdrant dense, BM25, RRF hybrid, cross-encoder rerank | ✅ tested and benchmarked |
| Neo4j schema, LLM extraction, validation, normalisation, entity resolution, parameterised writes, entity / relationship / multi-hop queries | ✅ tested (unit + real Neo4j) |
| LangGraph agent: planner, retrieval, graph, synthesis, verification, retry, step limit, tool logs | ✅ tested (scripted-LLM unit tests + live tests) |
| Native tool calling (Ollama) | ✅ exercised live |
| Native tool calling (Gemini) | ⚠️ implemented, **never run** (no API key) |
| Evaluation: 4 configurations, retrieval / answer / performance metrics, CSV / JSON / MD / PNG | ✅ run |
| FastAPI endpoints, Streamlit UI | ✅ API tests + live HTTP check; UI pages smoke-tested headless with Streamlit `AppTest` |
| docker-compose | ⚠️ written, not executed (no Docker on dev machine) |
| RAGAS integration | ❌ not added (custom judge used instead) |
| Human-verified gold labels, held-out test split | ❌ |

## 14. Limitations

- **LLM:** every reported result uses a 3B local model. Extraction quality is modest; for example, the graph contains a hallucinated "Attention Is All You Need USES BERT" edge and an affiliation mis-read as an author ("Paul G. Allen").
- **The judge is the system model.** It has self-evaluation bias and is visibly lenient.
- **Gold labels** were written by an AI assistant and not verified by a human. The benchmark is small: 37 questions over 5 papers.
- **No OCR.** Tables and equations come through as flat text, and math-heavy passages hurt dense retrieval.
- **Speed.** CPU cross-encoder reranking takes about 2 s per query. Graph extraction takes about 8 LLM calls per paper, roughly 1–2 minutes per paper on the dev GPU.
- **Concurrency.** The chunk store is a JSON file, so it suits one writer at a time. The API and scripts reload it when it changes on disk.
- **Graph status in the UI.** Background graph builds run in-process, so a restart loses queued jobs.

## 15. Future improvements

- Re-run the benchmark with Gemini (or another strong model) for both system and judge, and add a held-out split.
- Have humans verify the gold set, and grow it to 100+ questions with multi-hop questions designed around the graph.
- Learn the router instead of using the lexical backstop; skip verification for high-confidence simple answers to cut abstentions.
- Add structured table extraction, community summaries (Microsoft-GraphRAG style) for global questions, and a persistent job queue.
- Replace the JSON chunk store with SQLite, and cache embeddings and reranker scores.

