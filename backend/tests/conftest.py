"""Shared fixtures: an isolated storage folder per test session, sample documents indexed once."""

from __future__ import annotations

import os
from pathlib import Path

# The test suite never reads the developer's .env: no real API key, no network call, no quota
# used. Environment variables take precedence over .env files in pydantic-settings.
os.environ.update({"LLM_PROVIDER": "demo", "LLM_API_KEY": "", "LLM_BASE_URL": "",
                   "EMBEDDING_PROVIDER": "hashing", "APP_ENV": "test"})

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.core.config import REPO_ROOT, Settings
from app.main import create_app
from app.services.container import build_container

SAMPLES = REPO_ROOT / "data" / "sample_documents"


def make_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    storage = tmp_path_factory.mktemp("storage")
    return Settings(storage_dir=storage, app_env="test", llm_provider="demo",
                    embedding_provider="hashing", max_upload_mb=2, research_workers=1)


@pytest.fixture(scope="session")
def container(settings):
    c = build_container(settings)
    docs = c.documents.load_samples()
    for d in docs:
        c.documents.wait(d["id"])
    yield c
    c.shutdown()


@pytest.fixture(scope="session")
def client(settings, container):
    app = create_app(settings, container=container)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def sample_ids(container) -> dict[str, str]:
    """filename -> document id for the four bundled sample PDFs."""
    return {d["filename"]: d["id"] for d in container.db.list_documents() if d["is_sample"]}


@pytest.fixture(scope="session")
def demo_report(container, sample_ids):
    task = container.research.start(
        "Identify the main financial risks in these reports, compare their figures and list any "
        "contradictions with citations.", list(sample_ids.values()))
    container.research.wait(task["id"])
    return container.research.get(task["id"]), container.research.report(task["id"])
