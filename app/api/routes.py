"""HTTP endpoints (architecture.md §4.8, §7). Thin: validate → service → return.

    GET  /health            liveness + dataset status (503 if the dataset failed to load)
    GET  /meta              values for the UI's dropdowns
    POST /recommendations   preferences in, ranked recommendations out

Errors share one shape (see `middleware.error_body`):
    {"code": "...", "message": "...", "issues": [...], "request_id": "..."}
"""

from __future__ import annotations

import logging
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.middleware import error_body
from app.config import Settings
from app.data.repository import RestaurantStore
from app.models.request import EXTRAS_MAX_CHARS, MAX_CUISINES, PreferenceError, Preferences
from app.models.response import RecommendationResponse
from app.services.recommendation_service import RecommendationService, RecommendationUnavailableError

log = logging.getLogger(__name__)

router = APIRouter()

TOP_N_MAX = 10


# ---------------------------------------------------------------------------
# App state
# ---------------------------------------------------------------------------


@dataclass
class Stats:
    """Counters since startup, shown in /health (P5-34, P5-35)."""

    requests: int = 0
    llm_used: int = 0
    cached: int = 0
    empty: int = 0
    fallbacks: Counter[str] = field(default_factory=Counter)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, response: RecommendationResponse) -> None:
        m = response.meta
        with self._lock:
            self.requests += 1
            self.llm_used += int(m.llm_used)
            self.cached += int(m.cached)
            self.empty += int(not response.recommendations)
            if m.fallback_reason:
                self.fallbacks[m.fallback_reason] += 1
            if not m.cached:
                self.prompt_tokens += m.prompt_tokens or 0
                self.completion_tokens += m.completion_tokens or 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            fallbacks = sum(self.fallbacks.values())
            return {
                "requests": self.requests,
                "llm_used": self.llm_used,
                "cached": self.cached,
                "empty_results": self.empty,
                "fallbacks": fallbacks,
                "fallback_rate": round(fallbacks / self.requests, 3) if self.requests else 0.0,
                "fallback_reasons": dict(self.fallbacks),
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
            }


@dataclass
class AppState:
    """What the endpoints need; set at startup and kept on `app.state.ctx`."""

    settings: Settings
    repository: RestaurantStore | None = None
    service: RecommendationService | None = None
    load_error: str | None = None  # why the dataset is unavailable, if it is
    stats: Stats = field(default_factory=Stats)


class DatasetUnavailableError(RuntimeError):
    """The dataset could not be loaded at startup. Maps to 503 (P4-01, P4-03)."""


def _ctx(request: Request) -> AppState:
    return request.app.state.ctx


def _ready(request: Request) -> tuple[RestaurantStore, RecommendationService]:
    ctx = _ctx(request)
    if ctx.repository is None or ctx.service is None:
        raise DatasetUnavailableError(ctx.load_error or "dataset not loaded")
    return ctx.repository, ctx.service


def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


# ---------------------------------------------------------------------------
# Response models for /health and /meta
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str
    dataset_rows: int
    dataset_built_at: str | None = None
    city: str
    llm_configured: bool
    llm_model: str
    stats: dict[str, Any]


class MetaResponse(BaseModel):
    city: str
    locations: list[str]
    popular_locations: list[str]
    cuisines: list[str]
    budget_bands: dict[str, list[int | None]]
    default_top_n: int
    max_top_n: int
    max_cuisines: int
    extras_max_chars: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse, responses={503: {"description": "Dataset not loaded"}})
def health(request: Request) -> Any:
    ctx = _ctx(request)
    if ctx.repository is None or ctx.service is None:
        body = error_body("dataset_unavailable", ctx.load_error or "dataset not loaded", _request_id(request))
        return JSONResponse({"status": "unhealthy", **body}, status_code=503)
    repo = ctx.repository
    return HealthResponse(
        status="ok",
        dataset_rows=len(repo.all()),
        dataset_built_at=getattr(repo, "built_at", None),
        city=repo.city,
        llm_configured=ctx.service.llm_available,
        llm_model=ctx.service.llm_model,
        stats=ctx.stats.snapshot(),
    )


@router.get("/meta", response_model=MetaResponse)
def meta(request: Request) -> MetaResponse:
    repo, _ = _ready(request)
    settings = _ctx(request).settings
    return MetaResponse(
        city=repo.city,
        locations=repo.locations(),
        popular_locations=repo.popular_locations(),
        cuisines=repo.cuisines(),
        budget_bands=getattr(repo, "budget_bands", None) or _bands_from_settings(settings),
        default_top_n=settings.default_top_n,
        max_top_n=TOP_N_MAX,
        max_cuisines=MAX_CUISINES,
        extras_max_chars=EXTRAS_MAX_CHARS,
    )


# Sync on purpose: the LLM call blocks, so FastAPI runs this in its thread pool
# and other requests keep being served.
@router.post(
    "/recommendations",
    response_model=RecommendationResponse,
    responses={422: {"description": "Invalid preferences, with suggestions"}, 503: {"description": "Unavailable"}},
)
def recommendations(prefs: Preferences, request: Request) -> RecommendationResponse:
    _, service = _ready(request)
    resolved = service.resolve(prefs)  # PreferenceError → 422
    response = service.recommend(resolved)
    _ctx(request).stats.record(response)
    m = response.meta
    log.info(
        "recommendation",
        extra={
            # Normalized preferences. The free text is not logged, only its length (§10.3, P5-31).
            "location": resolved.location or resolved.city,
            "budget": resolved.budget,
            "cuisines": list(resolved.cuisines),
            "min_rating": resolved.min_rating,
            "extras_chars": len(resolved.extras or ""),
            "top_n": resolved.top_n,
            "total_matches": m.total_matches,
            "candidates": m.candidates_considered,
            "returned": len(response.recommendations),
            "relaxations": m.relaxations,
            "llm_used": m.llm_used,
            "model": m.model,
            "fallback_reason": m.fallback_reason,
            "dropped_ids": m.dropped_ids,
            "cached": m.cached,
            "prompt_tokens": m.prompt_tokens,
            "completion_tokens": m.completion_tokens,
            "latency_ms": m.latency_ms,
        },
    )
    return response


def _bands_from_settings(settings: Settings) -> dict[str, list[int | None]]:
    low, medium = settings.budget_low_max, settings.budget_medium_max
    return {"low": [0, low], "medium": [low + 1, medium], "high": [medium + 1, None]}


# ---------------------------------------------------------------------------
# Error mapping
# ---------------------------------------------------------------------------


def _field_name(loc: tuple[Any, ...] | list[Any]) -> str:
    parts = [str(p) for p in loc if p != "body"]
    return ".".join(parts) or "body"


async def _on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    issues = []
    for err in exc.errors():
        field = _field_name(err.get("loc", ()))
        message = err.get("msg", "invalid value")
        if field == "body" and err.get("type") in {"model_attributes_type", "dict_type", "json_invalid", "missing"}:
            message = "Request body must be a JSON object (Content-Type: application/json)."
        issues.append({"field": field, "message": message, "suggestions": []})
    message = "; ".join(f"{i['field']}: {i['message']}" for i in issues) or "Invalid request."
    body = error_body("invalid_request", message, _request_id(request), issues=issues)
    return JSONResponse(jsonable_encoder(body), status_code=422)


async def _on_preference_error(request: Request, exc: PreferenceError) -> JSONResponse:
    issues = [{"field": i.field, "message": i.message, "suggestions": list(i.suggestions)} for i in exc.issues]
    body = error_body("invalid_preferences", str(exc), _request_id(request), issues=issues)
    return JSONResponse(body, status_code=422)


async def _on_unavailable(request: Request, exc: RecommendationUnavailableError) -> JSONResponse:
    body = error_body(
        "recommendations_unavailable",
        "The AI recommender is unavailable right now. Please try again shortly.",
        _request_id(request),
    )
    return JSONResponse(body, status_code=503)


async def _on_dataset_unavailable(request: Request, exc: DatasetUnavailableError) -> JSONResponse:
    log.error("dataset unavailable", extra={"reason": str(exc)})
    body = error_body(
        "dataset_unavailable", "Restaurant data is not available right now. Please try again later.", _request_id(request)
    )
    return JSONResponse(body, status_code=503)


_HTTP_CODES = {404: "not_found", 405: "method_not_allowed", 413: "payload_too_large", 415: "unsupported_media_type"}


async def _on_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    body = error_body(_HTTP_CODES.get(exc.status_code, "http_error"), message, _request_id(request))
    return JSONResponse(body, status_code=exc.status_code, headers=getattr(exc, "headers", None))


EXCEPTION_HANDLERS = {
    RequestValidationError: _on_validation_error,
    PreferenceError: _on_preference_error,
    RecommendationUnavailableError: _on_unavailable,
    DatasetUnavailableError: _on_dataset_unavailable,
    StarletteHTTPException: _on_http_error,
}
