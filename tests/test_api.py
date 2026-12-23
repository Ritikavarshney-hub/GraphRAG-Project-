"""API contract tests (FastAPI TestClient) with services wired to in-memory test doubles."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.config.settings import Settings
from app.main import app
from app.services import Services
from tests.fakes import ScriptedLLM, tool_response


@pytest.fixture
def client(tmp_stack, tmp_path):
    pipeline, retrieval, dstore = tmp_stack

    def h(prompt, system, json_mode, tools, purpose):
        if purpose == "planner":
            return {"complexity": "simple", "needs_graph": False, "sub_questions": [], "key_entities": []}
        if purpose == "retrieval_tool_selection":
            return tool_response(("bm25_search", {"query": "BLEU"}))
        if purpose == "synthesis":
            return "28.4 BLEU [1]."
        return {"claims": [{"id": 1, "supported": True}]}

    settings = Settings(_env_file=None, results_dir=tmp_path / "results")
    svc = Services(settings, retrieval.embedder, retrieval.vector_store, dstore, retrieval, pipeline,
                   llm=ScriptedLLM(h), graph_error="not connected in tests")
    svc.connect_graph = lambda: False  # never reach for a real Neo4j from API tests
    app.dependency_overrides[routes.services] = lambda: svc
    routes._engine = None
    yield TestClient(app)
    app.dependency_overrides.clear()
    routes._engine = None


def test_health_reports_degraded_without_graph(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded" and body["components"]["graph"]["ok"] is False


def test_query_before_upload_is_409(client):
    assert client.post("/query", json={"question": "What is BLEU?", "mode": "basic"}).status_code == 409


def test_upload_list_query_flow(client, sample_pdf_bytes):
    r = client.post("/documents/upload", files={"file": ("paper.pdf", sample_pdf_bytes, "application/pdf")})
    assert r.status_code == 201, r.text
    up = r.json()
    assert up["status"] == "indexed" and up["n_chunks"] > 0
    assert "unavailable" in up["graph_status"]  # graph explicitly reported as unavailable, not faked

    r2 = client.post("/documents/upload", files={"file": ("again.pdf", sample_pdf_bytes, "application/pdf")})
    assert r2.json()["status"] == "duplicate"

    docs = client.get("/documents").json()
    assert len(docs) == 1 and docs[0]["doc_name"] == "paper.pdf"

    q = client.post("/query", json={"question": "What BLEU score?", "mode": "agentic"}).json()
    assert q["answer"] == "28.4 BLEU [1]." and q["citations"][0]["page_number"] == 2
    assert q["tool_calls"][0]["tool"] == "bm25_search"
    assert q["trace"][0] == "planner"

    b = client.post("/query", json={"question": "What BLEU score?", "mode": "hybrid"}).json()
    assert b["plan"] is None and b["trace"] == ["retrieve", "synthesize"]

    rr = client.get("/retrieve", params={"q": "BLEU score", "mode": "bm25"}).json()
    assert rr["results"][0]["page_number"] == 2


def test_upload_rejects_non_pdf(client):
    r = client.post("/documents/upload", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 422 and "PDF" in r.json()["detail"]


def test_query_validation(client):
    assert client.post("/query", json={"question": "hi", "mode": "basic"}).status_code == 422
    assert client.post("/query", json={"question": "valid question", "mode": "nope"}).status_code == 422


def test_graph_unavailable_is_503(client):
    r = client.get("/graph")
    assert r.status_code == 503 and "unavailable" in r.json()["detail"]


def test_delete_document(client, sample_pdf_bytes):
    doc_id = client.post("/documents/upload", files={"file": ("p.pdf", sample_pdf_bytes, "application/pdf")}).json()["doc_id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{doc_id}").status_code == 404
