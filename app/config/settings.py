"""Central application configuration, loaded from environment variables / `.env`.

All secrets are typed as ``SecretStr`` so they are never printed by accident
(``repr(settings)`` shows ``**********``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed settings for every GraphMind component."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ---------------- LLM ----------------
    # "auto" = Gemini when GEMINI_API_KEY is set, otherwise the local Ollama model.
    llm_provider: Literal["auto", "gemini", "ollama"] = "auto"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    llm_temperature: float = 0.0
    llm_timeout_s: float = 180.0
    llm_max_retries: int = 3
    # Optional pricing (USD per 1M tokens) used for cost estimates. 0 = not configured.
    llm_input_cost_per_1m: float = 0.0
    llm_output_cost_per_1m: float = 0.0

    # ---------------- Embeddings / reranking ----------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Instruction prefix some retrieval models expect on queries (e.g. BGE). Use "" for models without one (e.g. all-MiniLM-L6-v2).
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str = "cpu"

    # ---------------- Qdrant ----------------
    # If QDRANT_URL is set a Qdrant server is used; otherwise embedded local mode at QDRANT_PATH.
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_path: Path = PROJECT_ROOT / "data" / "qdrant"
    qdrant_collection: str = "graphmind_chunks"

    # ---------------- Neo4j ----------------
    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("")
    neo4j_database: str = "neo4j"

    # ---------------- Ingestion ----------------
    chunk_size_words: int = Field(180, ge=20, le=1000)
    chunk_overlap_words: int = Field(40, ge=0, le=500)
    max_upload_mb: int = 50
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    # Max number of LLM extraction calls per document (cost / latency guard).
    kg_max_extraction_calls_per_doc: int = 8

    # ---------------- Retrieval ----------------
    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60

    # ---------------- Agent ----------------
    agent_max_steps: int = 12
    agent_max_retrieval_retries: int = 1
    agent_unsupported_threshold: float = 0.34

    # ---------------- Evaluation / API ----------------
    benchmarks_dir: Path = PROJECT_ROOT / "data" / "benchmarks"
    results_dir: Path = PROJECT_ROOT / "data" / "results"
    api_base_url: str = "http://127.0.0.1:8000"
    log_level: str = "INFO"

    @property
    def resolved_llm_provider(self) -> Literal["gemini", "ollama"]:
        """Return the concrete provider after resolving ``auto``."""
        if self.llm_provider == "auto":
            key = self.gemini_api_key.get_secret_value() if self.gemini_api_key else ""
            return "gemini" if key.strip() else "ollama"
        return self.llm_provider

    @property
    def llm_model_name(self) -> str:
        return self.gemini_model if self.resolved_llm_provider == "gemini" else self.ollama_model


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
