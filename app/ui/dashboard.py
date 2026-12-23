"""GraphMind Streamlit UI. Talks to the FastAPI backend over HTTP.

Run:  streamlit run app/ui/dashboard.py
"""

from __future__ import annotations

import html
import json
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.config.settings import get_settings  # noqa: E402

SETTINGS = get_settings()
API = SETTINGS.api_base_url.rstrip("/")
TYPE_COLORS = {"ResearchPaper": "#e45756", "Author": "#9d755d", "Method": "#4c78a8", "Model": "#f58518",
               "Dataset": "#54a24b", "Concept": "#b279a2", "Metric": "#eeca3b", "Task": "#72b7b2"}

st.set_page_config(page_title="GraphMind", page_icon="🧠", layout="wide")


def api(method: str, path: str, timeout: float = 600, **kw):
    try:
        r = httpx.request(method, f"{API}{path}", timeout=timeout, **kw)
    except httpx.HTTPError as exc:
        st.error(f"Backend not reachable at {API}: {exc}. Start it with `uvicorn app.main:app`.")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = r.text
        st.error(f"{r.status_code}: {detail}")
        return None
    return r.json() if r.content else {}


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🧠 GraphMind")
st.sidebar.caption("Agentic GraphRAG over research papers")
page = st.sidebar.radio("Page", ["Research chat", "Documents", "Retrieval inspector", "Knowledge graph", "Evaluation", "System"])
health = api("GET", "/health", timeout=10)
if health:
    c = health["components"]
    st.sidebar.markdown(
        f"**Status:** `{health['status']}`  \n"
        f"Vector store: {'✅' if c['vector_store']['ok'] else '❌'} ({c['vector_store']['points']} chunks)  \n"
        f"Graph: {'✅' if c['graph']['ok'] else '❌'}  \n"
        f"LLM: {'✅' if c['llm']['ok'] else '❌'} `{c['llm']['provider']}/{c['llm']['model']}`"
    )


# ------------------------------------------------------------------ chat
def render_result(res: dict) -> None:
    st.markdown(res["answer"])
    cols = st.columns(5)
    cols[0].metric("Mode", res["mode"])
    cols[1].metric("Latency", f"{res['latency_ms'] / 1000:.1f}s")
    cols[2].metric("LLM calls", res["usage"].get("llm_calls", 0))
    cols[3].metric("Tokens in/out", f"{res['usage'].get('input_tokens', 0)}/{res['usage'].get('output_tokens', 0)}")
    cols[4].metric("Abstained", "yes" if res["abstained"] else "no")

    if res["citations"]:
        st.subheader("Citations")
        for c in res["citations"]:
            label = f"[{c['id']}] {c.get('doc_name') or c.get('doc_id')} — page {c.get('page_number')} ({c['kind']})"
            with st.expander(label):
                st.write(c["text"])

    tab_tools, tab_plan, tab_pass, tab_graph, tab_raw = st.tabs(
        ["🔧 Tool calls", "🧭 Plan & verification", "📄 Retrieved passages", "🕸️ Graph evidence", "Raw"])
    with tab_tools:
        st.caption("Every tool actually executed, who selected it (llm / fallback / fixed pipeline) and why.")
        st.write("**Execution trace:** " + " → ".join(res["trace"]))
        if res["tool_calls"]:
            st.dataframe(pd.DataFrame([{
                "node": t["node"], "tool": t["tool"], "arguments": json.dumps(t["arguments"]), "reason": t["reason"],
                "selected_by": t["selected_by"], "results": t["n_results"], "ms": t["latency_ms"], "error": t["error"],
            } for t in res["tool_calls"]]), width="stretch")
    with tab_plan:
        if res.get("plan"):
            st.json(res["plan"])
        else:
            st.info("Fixed pipeline: no planner.")
        if res.get("verification"):
            st.json(res["verification"])
        if res.get("errors"):
            st.warning("\n".join(res["errors"]))
    with tab_pass:
        for i, p in enumerate(res["passages"], 1):
            st.markdown(f"**[{i}] {p['doc_name']} p.{p['page_number']}** · {p['method']} · score {p['score']:.3f} · `{p['chunk_id']}`")
            st.caption(p["text"][:1200])
    with tab_graph:
        if res["facts"]:
            st.dataframe(pd.DataFrame([{"#": f"G{i}", "subject": f["subject"], "relation": f["relation"], "object": f["object"],
                                        "doc": f.get("doc_name"), "page": f.get("page_number"), "evidence": f.get("evidence")}
                                       for i, f in enumerate(res["facts"], 1)]), width="stretch")
        else:
            st.info("No graph evidence used for this answer.")
    with tab_raw:
        st.json(res)


if page == "Research chat":
    st.header("Research chat")
    mode = st.radio("Configuration", ["agentic", "graphrag", "hybrid", "basic"], horizontal=True,
                    help="agentic = LangGraph agent with LLM tool selection + verification; others are fixed pipelines")
    examples = ["How many attention heads does the Transformer use?",
                "RAG's retriever is initialized from a pre-trained model. Which model is that, and what networks does it use as encoders?",
                "What is the difference between RAG-Sequence and RAG-Token?",
                "What accuracy does GPT-4 achieve on MMLU according to these papers?"]
    ex = st.selectbox("Example questions", ["—"] + examples)
    question = st.text_area("Question", value="" if ex == "—" else ex, height=80)
    if st.button("Ask", type="primary") and question.strip():
        with st.spinner(f"Running {mode} pipeline..."):
            res = api("POST", "/query", json={"question": question, "mode": mode})
        if res:
            st.session_state.setdefault("history", []).insert(0, res)
    for i, res in enumerate(st.session_state.get("history", [])):
        with st.container(border=True):
            st.markdown(f"#### Q: {res['question']}")
            if i == 0:
                render_result(res)
            else:
                with st.expander("Show answer"):
                    render_result(res)

# ------------------------------------------------------------------ documents
elif page == "Documents":
    st.header("Documents")
    files = st.file_uploader("Upload research papers (PDF)", type=["pdf"], accept_multiple_files=True)
    build_graph = st.checkbox("Build knowledge graph (LLM entity extraction, runs in background)", value=True)
    if st.button("Ingest", type="primary", disabled=not files):
        for f in files:
            with st.spinner(f"Ingesting {f.name}..."):
                res = api("POST", "/documents/upload", params={"build_graph": build_graph},
                          files={"file": (f.name, f.getvalue(), "application/pdf")})
            if res:
                st.success(f"{f.name}: {res['status']} · {res['n_pages']} pages · {res['n_chunks']} chunks · "
                           f"{res['seconds']:.1f}s · graph: {res['graph_status']}")
    st.subheader("Indexed documents")
    docs = api("GET", "/documents") or []
    if docs:
        df = pd.DataFrame(docs)[["doc_name", "title", "year", "page_count", "n_chunks", "graph_status", "doc_id"]]
        st.dataframe(df, width="stretch")
        sel = st.selectbox("(Re)build graph for", [d["doc_id"] for d in docs],
                           format_func=lambda i: next(d["doc_name"] for d in docs if d["doc_id"] == i))
        if st.button("Build graph"):
            st.info(api("POST", f"/documents/{sel}/graph"))
        if st.button("Refresh"):
            st.rerun()
    else:
        st.info("No documents yet.")

# ------------------------------------------------------------------ retrieval
elif page == "Retrieval inspector":
    st.header("Retrieval inspector")
    q = st.text_input("Query", "DPR top-20 accuracy on Natural Questions compared with BM25")
    k = st.slider("top-k", 1, 10, 5)
    if st.button("Compare retrieval modes", type="primary"):
        cols = st.columns(4)
        for col, mode in zip(cols, ["dense", "bm25", "hybrid", "hybrid_rerank"]):
            res = api("GET", "/retrieve", params={"q": q, "mode": mode, "top_k": k})
            with col:
                st.markdown(f"**{mode}** · {res['latency_ms']:.0f} ms")
                for r in res["results"]:
                    with st.expander(f"{r['doc_name']} p.{r['page_number']} · {r['score']:.3f}"):
                        st.caption(r["text"][:800])
                        st.json(r["scores"])

# ------------------------------------------------------------------ graph
elif page == "Knowledge graph":
    st.header("Knowledge graph explorer")
    c1, c2 = st.columns([3, 1])
    center = c1.text_input("Center entity (empty = whole graph)", "")
    limit = c2.number_input("Max edges", 10, 1000, 200)
    g = api("GET", "/graph", params={"center": center or None, "limit": limit})
    if g:
        s1, s2 = st.columns(2)
        s1.write("**Nodes by type**")
        s1.dataframe(pd.Series(g["stats"]["nodes"], name="count"))
        s2.write("**Relationships by type**")
        s2.dataframe(pd.Series(g["stats"]["relationships"], name="count"))
        if g["nodes"]:
            from pyvis.network import Network

            net = Network(height="650px", width="100%", directed=True, bgcolor="#ffffff", cdn_resources="in_line")
            # Entity names are LLM output derived from uploaded PDFs: untrusted. Escape before they are
            # embedded in the JS-enabled iframe (prevents e.g. "</script>" breaking out of pyvis' inline JSON).
            for n in g["nodes"]:
                safe = html.escape(n["name"], quote=True)
                net.add_node(html.escape(n["id"], quote=True), label=safe[:40], title=f"{html.escape(n['type'])}: {safe}",
                             color=TYPE_COLORS.get(n["type"], "#999"), size=22 if n["type"] == "ResearchPaper" else 12)
            for e in g["edges"]:
                net.add_edge(html.escape(e["source"], quote=True), html.escape(e["target"], quote=True),
                             label=html.escape(e["relation"]), arrows="to", font={"size": 8})
            net.repulsion(node_distance=140, spring_length=160)
            st.iframe(net.generate_html(), height=670)
            st.caption(" · ".join(f"<span style='color:{c}'>●</span> {t}" for t, c in TYPE_COLORS.items()), unsafe_allow_html=True)
            with st.expander("Edge list"):
                names = {n["id"]: n["name"] for n in g["nodes"]}
                st.dataframe(pd.DataFrame([{"source": names[e["source"]], "relation": e["relation"], "target": names[e["target"]]}
                                           for e in g["edges"]]), width="stretch")
        else:
            st.info("Graph is empty — ingest documents with graph building enabled.")

# ------------------------------------------------------------------ evaluation
elif page == "Evaluation":
    st.header("Evaluation dashboard")
    st.caption("Deterministic metrics are computed against author-annotated gold pages/keywords. "
               "Judge scores come from an LLM judge and are automated estimates, not human ground truth.")
    results_dir = SETTINGS.results_dir
    reports = sorted(results_dir.glob("benchmark_report_*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    if reports:
        rep = st.selectbox("Report", reports, format_func=lambda p: p.name)
        text = rep.read_text(encoding="utf-8")
        body_lines = [ln for ln in text.splitlines() if not ln.startswith("![")]
        st.markdown("\n".join(body_lines))
        for ln in text.splitlines():
            if ln.startswith("!["):
                img = results_dir / ln[ln.index("(") + 1 : ln.rindex(")")]
                if img.exists():
                    st.image(str(img))
    else:
        st.info("No benchmark reports yet. Run `python scripts/run_benchmark.py` or start a job below.")
    qa_csvs = sorted(results_dir.glob("benchmark_qa_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if qa_csvs:
        with st.expander("Per-question QA results (latest)"):
            st.dataframe(pd.read_csv(qa_csvs[0]), width="stretch")

    st.subheader("Run a new evaluation")
    c1, c2, c3 = st.columns(3)
    modes = c1.multiselect("Configurations", ["basic", "hybrid", "graphrag", "agentic"], ["basic", "hybrid", "graphrag", "agentic"])
    retrieval_only = c2.checkbox("Retrieval only (fast, no LLM)", value=True)
    judge = c2.checkbox("LLM judge", value=True)
    limit = c3.number_input("Question limit (0 = all)", 0, 500, 0)
    if st.button("Start evaluation job"):
        job = api("POST", "/evaluate", json={"modes": modes, "retrieval_only": retrieval_only, "judge": judge,
                                             "limit": int(limit) or None})
        if job:
            st.session_state["eval_job"] = job["job_id"]
    if jid := st.session_state.get("eval_job"):
        status = api("GET", f"/evaluate/{jid}")
        st.write(status)
        if status and status["status"] == "running":
            time.sleep(3)
            st.rerun()

# ------------------------------------------------------------------ system
elif page == "System":
    st.header("System")
    st.json(health or {})
    st.write("**Configuration** (secrets hidden)")
    st.json({k: str(v) for k, v in SETTINGS.model_dump().items() if "key" not in k and "password" not in k})
