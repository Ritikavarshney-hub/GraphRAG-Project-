"""HTTP routes. Thin layer: validation + delegation to services; no business logic here."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile

from app.agents.pipelines import QueryEngine
from app.api.schemas import (
    DocumentInfo,
    EvaluateRequest,
    EvaluateResponse,
    GraphResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrieveResponse,
    UploadResponse,
)
from app.ingestion.pdf_loader import PDFValidationError
from app.llm.base import LLMError
from app.logging_config import get_logger
from app.services import Services, get_services

log = get_logger(__name__)
router = APIRouter()

_engine: QueryEngine | None = None
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def services() -> Services:
    return get_services()


def engine(svc: Services = Depends(services)) -> QueryEngine:
    global _engine
    if _engine is None:
        _engine = QueryEngine(svc)
    return _engine


# ------------------------------------------------------------------ health
@router.get("/health", response_model=HealthResponse)
def health(svc: Services = Depends(services)) -> HealthResponse:
    comp = svc.status()
    ok = comp["vector_store"]["ok"] and comp["llm"]["ok"] and comp["graph"]["ok"]
    return HealthResponse(status="ok" if ok else "degraded", components=comp)


# ------------------------------------------------------------------ documents
def _build_graph_bg(svc: Services, doc_id: str) -> None:
    svc.doc_store.update_document(doc_id, graph_status="building")
    try:
        detail = svc.build_graph_for_doc_id(doc_id)
        svc.doc_store.update_document(doc_id, graph_detail=detail)
    except Exception as exc:
        log.error("background graph build failed", extra={"doc_id": doc_id, "error": str(exc)})
        svc.doc_store.update_document(doc_id, graph_status="failed", graph_detail={"error": str(exc)[:300]})


@router.post("/documents/upload", response_model=UploadResponse, status_code=201)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    build_graph: bool = Query(True, description="Run LLM entity extraction into Neo4j in the background"),
    svc: Services = Depends(services),
) -> UploadResponse:
    data = await file.read()
    name = Path(file.filename or "upload.pdf").name
    try:
        res = svc.pipeline.ingest_bytes(data, name)  # vector + BM25 index (synchronous)
    except PDFValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        log.error("ingestion failed", extra={"doc_name": name, "error": str(exc)})
        raise HTTPException(500, f"Ingestion failed: {exc}") from exc
    graph_status = res.graph_status if res.status == "duplicate" else "not_built"
    if build_graph and graph_status != "built":
        if svc.llm is None or svc.graph is None:
            graph_status = "unavailable (" + ("LLM" if svc.llm is None else "Neo4j") + " not configured)"
        else:
            svc.doc_store.update_document(res.doc_id, graph_status="queued")
            background.add_task(_build_graph_bg, svc, res.doc_id)
            graph_status = "queued"
    return UploadResponse(**res.model_dump(exclude={"graph_status", "graph_detail"}), graph_status=graph_status)


@router.get("/documents", response_model=list[DocumentInfo])
def list_documents(svc: Services = Depends(services)) -> list[DocumentInfo]:
    return [DocumentInfo.model_validate(d) for d in svc.doc_store.list_documents()]


@router.post("/documents/{doc_id}/graph", status_code=202)
def build_graph(doc_id: str, background: BackgroundTasks, svc: Services = Depends(services)) -> dict:
    if svc.doc_store.get_document(doc_id) is None:
        raise HTTPException(404, "document not found")
    svc.doc_store.update_document(doc_id, graph_status="queued")
    background.add_task(_build_graph_bg, svc, doc_id)
    return {"doc_id": doc_id, "graph_status": "queued"}


@router.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, svc: Services = Depends(services)) -> None:
    if svc.doc_store.get_document(doc_id) is None:
        raise HTTPException(404, "document not found")
    svc.pipeline.delete(doc_id)
    if svc.graph_builder is not None:
        svc.graph_builder.delete_document(doc_id)


# ------------------------------------------------------------------ query / retrieval
@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, eng: QueryEngine = Depends(engine)) -> QueryResponse:
    if not eng.svc.doc_store.list_documents():
        raise HTTPException(409, "No documents indexed yet. Upload a PDF first.")
    try:
        out = eng.answer(req.question, req.mode)
    except (LLMError, RuntimeError) as exc:
        raise HTTPException(503, f"LLM / backend unavailable: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    keys = QueryResponse.model_fields.keys()
    return QueryResponse(**{k: out.get(k) for k in keys if k in out})


@router.get("/retrieve", response_model=RetrieveResponse)
def retrieve(
    q: str = Query(..., min_length=2, max_length=500),
    mode: str = Query("hybrid_rerank", pattern="^(dense|bm25|hybrid|hybrid_rerank)$"),
    top_k: int = Query(5, ge=1, le=20),
    svc: Services = Depends(services),
) -> RetrieveResponse:
    res = svc.retrieval.search(q, mode=mode, top_k=top_k)  # type: ignore[arg-type]
    return RetrieveResponse(query=q, mode=mode, latency_ms=round(svc.retrieval.last_latency_ms, 1),
                            results=[r.model_dump() for r in res])


# ------------------------------------------------------------------ graph
@router.get("/graph", response_model=GraphResponse)
def graph(
    center: str | None = Query(None, max_length=100),
    limit: int = Query(150, ge=1, le=1000),
    svc: Services = Depends(services),
) -> GraphResponse:
    try:
        g = svc.require_graph()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    sub = g.subgraph(limit=limit, center=center)
    return GraphResponse(nodes=sub["nodes"], edges=sub["edges"], stats=g.stats())


# ------------------------------------------------------------------ evaluation
def _run_eval_job(job_id: str, req: EvaluateRequest, svc: Services) -> None:
    from app.evaluation.benchmark import BenchmarkRunner, save_rows
    from app.evaluation.dataset import load_dataset
    from app.evaluation.report import build_report

    job = _jobs[job_id]
    try:
        ds = load_dataset(svc.settings.benchmarks_dir / "graphmind_bench_v1.json")
        runner = BenchmarkRunner(svc, ds)
        s = svc.settings
        meta = {"dataset": ds.name, "llm": f"{s.resolved_llm_provider}/{s.llm_model_name}",
                "judge": f"same LLM ({s.llm_model_name})" if req.judge else "disabled", "source": "API /evaluate"}
        rrows = runner.run_retrieval()
        save_rows(rrows, s.results_dir, "benchmark_retrieval", meta)
        qrows = None
        if not req.retrieval_only:
            def progress(i, total, row):
                job["progress"] = f"{i}/{total}"
            qrows = runner.run_qa(req.modes, judge=req.judge, limit=req.limit, progress=progress)
            save_rows(qrows, s.results_dir, "benchmark_qa", meta)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job.update(status="done", report=str(build_report(rrows, qrows, meta, s.results_dir, stamp)))
    except Exception as exc:
        log.error("evaluation job failed", extra={"job_id": job_id, "error": str(exc)})
        job.update(status="failed", error=str(exc)[:500])
    job["finished"] = time.time()


@router.post("/evaluate", response_model=EvaluateResponse, status_code=202)
def evaluate(req: EvaluateRequest, svc: Services = Depends(services)) -> EvaluateResponse:
    with _jobs_lock:
        if any(j["status"] == "running" for j in _jobs.values()):
            raise HTTPException(409, "An evaluation job is already running")
        job_id = uuid.uuid4().hex[:12]
        _jobs[job_id] = {"status": "running", "started": time.time(), "request": req.model_dump(), "progress": "0"}
    threading.Thread(target=_run_eval_job, args=(job_id, req, svc), daemon=True).start()
    return EvaluateResponse(job_id=job_id, status="running")


@router.get("/evaluate/{job_id}", response_model=EvaluateResponse)
def evaluate_status(job_id: str) -> EvaluateResponse:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    return EvaluateResponse(job_id=job_id, status=job["status"], detail={k: v for k, v in job.items() if k != "status"})


@router.get("/evaluate", response_model=list[dict])
def list_results(svc: Services = Depends(services)) -> list[dict]:
    """Benchmark artefacts on disk (most recent first)."""
    files = sorted(svc.settings.results_dir.glob("benchmark_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [{"name": f.name, "bytes": f.stat().st_size, "modified": f.stat().st_mtime} for f in files]
