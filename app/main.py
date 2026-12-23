"""FastAPI application entry point.

Run:  uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config.settings import get_settings
from app.logging_config import get_logger, setup_logging
from app.services import get_services

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(get_settings().log_level)
    svc = get_services()  # load models / connect stores once at startup
    svc.embedder.embed_query("warm-up")
    if svc.retrieval.reranker is not None:
        svc.retrieval.reranker.score("warm-up", ["warm-up"])
    log.info("graphmind api started", extra={"status": svc.status()})
    yield
    if svc.neo4j is not None:
        svc.neo4j.close()


app = FastAPI(
    title="GraphMind API",
    description="Agentic GraphRAG over research papers: ingestion, hybrid retrieval, knowledge graph, agent QA, evaluation.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled error", extra={"path": request.url.path})
    return JSONResponse(status_code=500, content={"detail": f"Internal error: {type(exc).__name__}: {exc}"})
