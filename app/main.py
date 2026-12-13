"""FastAPI application (architecture.md §4.8).

Run:
    uvicorn app.main:app --reload

`create_app()` builds the app. With no arguments it loads the dataset from
DATA_PATH at startup. Tests pass a ready repository (and a fake LLM through the
service) instead.

If the dataset is missing or unreadable, the app still starts so the problem is
visible: `/health` answers 503 with the reason, and `/meta` and
`/recommendations` answer 503 (edge cases P4-01 to P4-03).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.middleware import REQUEST_ID_HEADER, RequestContextMiddleware
from app.api.routes import EXCEPTION_HANDLERS, AppState, router
from app.config import Settings, get_settings
from app.data.repository import RestaurantRepository, RestaurantStore
from app.logging_config import setup_logging
from app.services.recommendation_service import RecommendationService

log = logging.getLogger(__name__)


def _load(state: AppState) -> None:
    """Load the dataset and build the service; record the reason on failure."""
    s = state.settings
    try:
        repo = RestaurantRepository.from_files(s.data_path, s.metadata_path)
    except Exception as e:  # missing, corrupted, or wrong schema (P4-01, P4-02)
        state.load_error = f"{type(e).__name__}: {e}"
        log.error("could not load the dataset; the API will answer 503", extra={"reason": state.load_error})
        return
    state.repository = repo
    state.service = RecommendationService(repo, settings=s)
    log.info("dataset loaded", extra={"rows": len(repo), "built_at": repo.built_at})


def create_app(
    settings: Settings | None = None,
    *,
    repository: RestaurantStore | None = None,
    service: RecommendationService | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    state = AppState(settings=settings)
    if repository is not None:
        state.repository = repository
        state.service = service or RecommendationService(repository, settings=settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(settings.log_level, settings.log_format)
        if state.repository is None and state.load_error is None:
            _load(state)
        yield

    app = FastAPI(
        title="Restaurant Recommendation API",
        version="0.1.0",
        description="AI-ranked restaurant recommendations from the Zomato Bangalore dataset.",
        lifespan=lifespan,
    )
    app.state.ctx = state
    app.include_router(router)
    for exc_type, handler in EXCEPTION_HANDLERS.items():
        app.add_exception_handler(exc_type, handler)

    # Added last = outermost: request IDs and the 500 handler cover CORS responses too.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(RequestContextMiddleware, max_body_bytes=settings.max_request_bytes)
    return app


app = create_app()

__all__ = ["app", "create_app", "REQUEST_ID_HEADER"]
