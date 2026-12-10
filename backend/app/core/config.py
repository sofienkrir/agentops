"""Typed application settings, read from environment variables or the `.env` file.

Every setting has a safe default, so AgentOps starts with no configuration at all:
deterministic demo provider, local hashing embeddings, local storage folder.

Relative paths are resolved against the repository root (the folder that contains
`backend/`, `frontend/` and `storage/`), whatever folder you start the server from.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> parents[3] is the repository root
REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"


def resolve_path(value: Path | str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    app_name: str = "AgentOps"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # ---- Storage -----------------------------------------------------------------
    storage_dir: Path = Path("storage")
    sample_documents_dir: Path = Path("data/sample_documents")

    # ---- Upload limits -----------------------------------------------------------
    max_upload_mb: int = 20
    max_files_per_upload: int = 10
    max_pages_per_document: int = 300

    # ---- Chunking ----------------------------------------------------------------
    chunk_size_chars: int = 700
    chunk_overlap_chars: int = 120

    # ---- Embeddings & retrieval ---------------------------------------------------
    # "hashing": local, deterministic, no download (lexical signal; works offline).
    # "sentence_transformers": real semantic embeddings; downloads the model once.
    embedding_provider: Literal["hashing", "sentence_transformers"] = "hashing"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hashing_dimensions: int = 1024
    retrieval_mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    retrieval_top_k: int = 6
    retrieval_min_score: float = 0.0

    # ---- LLM provider ---------------------------------------------------------------
    # "demo": deterministic, no network, clearly labelled in the UI and reports.
    # "groq": Groq's OpenAI-compatible API (needs LLM_API_KEY).
    # "openai_compatible": any OpenAI-compatible server (Ollama, LM Studio, OpenRouter...).
    llm_provider: Literal["demo", "groq", "openai_compatible"] = "demo"
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.1
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    # Reasoning models only (e.g. Groq gpt-oss): "low" | "medium" | "high". Empty = provider default,
    # except Groq gpt-oss models, which get "low" (fewer tokens, fewer rate-limit errors).
    llm_reasoning_effort: Literal["", "low", "medium", "high"] = ""
    # With a language model: the model proposes figures, AgentOps checks each one (see llm_figures.py).
    llm_figure_extraction: bool = True

    # ---- Workflow -------------------------------------------------------------------
    max_sub_questions: int = 6
    max_retrieval_rounds: int = 2
    evidence_per_question: int = 4
    research_workers: int = 2

    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173")

    @field_validator("storage_dir", "sample_documents_dir", mode="after")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return resolve_path(value)

    @field_validator("llm_api_key", mode="before")
    @classmethod
    def _empty_key_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    # Derived paths ---------------------------------------------------------------------
    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.storage_dir / "chroma"

    @property
    def tmp_dir(self) -> Path:
        return self.storage_dir / "tmp"

    @property
    def database_path(self) -> Path:
        return self.storage_dir / "agentops.db"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_directories(self) -> None:
        for folder in (self.storage_dir, self.uploads_dir, self.chroma_dir, self.tmp_dir):
            folder.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
