"""FastAPI application factory.

    uvicorn app.main:app --reload --port 8000      (run from the backend/ folder)

Swagger UI: http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api.routes import documents, research, search, system
from app.core.config import Settings, get_settings
from app.core.errors import AppError, error_body
from app.core.logging import configure_logging
from app.services.container import Container, build_container

logger = logging.getLogger(__name__)

API_PREFIX = "/api/v1"

DESCRIPTION = """
AgentOps runs multi-step research tasks over your PDF documents with a LangGraph
workflow: plan, retrieve evidence (hybrid search over ChromaDB + BM25), run
deterministic tools, verify every claim against its sources, and produce a cited report.

Without an LLM API key the app runs in **demo mode** (deterministic, clearly labelled).
"""


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = container or build_container(settings)
        info = app.state.container.provider.info()
        logger.info("AgentOps %s ready | LLM: %s | embeddings: %s | storage: %s",
                    __version__, info.message, app.state.container.embedder.id, settings.storage_dir)
        yield
        app.state.container.shutdown()

    app = FastAPI(title="AgentOps API", version=__version__, description=DESCRIPTION,
                  lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(error_body(exc.code, exc.message, exc.details), exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        problems = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "message": e["msg"]}
                    for e in exc.errors()]
        message = "; ".join(f"{p['field']}: {p['message']}" for p in problems)
        return JSONResponse(error_body("validation_error", message, {"errors": problems}), 422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return JSONResponse(error_body(code, str(exc.detail)), exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return JSONResponse(error_body("internal_error",
                                       "Unexpected server error. See the server log."), 500)

    for router in (system.router, documents.router, search.router, research.router):
        app.include_router(router, prefix=API_PREFIX)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    return app


app = create_app()
