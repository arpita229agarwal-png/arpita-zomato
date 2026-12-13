"""Small HTTP client the Streamlit UI uses to talk to the API.

The UI never imports the backend: it only calls the API, so the two can be
deployed separately. Settings come from environment variables or the project's
`.env`:

    API_URL               where the API runs (default http://localhost:8000)
    UI_REQUEST_TIMEOUT_S  how long to wait for recommendations (default 60)

Every failure is raised as `ApiError` with a message that is safe to show.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class UISettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    api_url: str = "http://localhost:8000"
    ui_request_timeout_s: float = Field(60.0, gt=0)
    meta_timeout_s: float = Field(10.0, gt=0)


@lru_cache
def get_ui_settings() -> UISettings:
    return UISettings()


@dataclass
class Issue:
    field: str
    message: str
    suggestions: list[str] = field(default_factory=list)


class ApiError(Exception):
    """A request failed. `message` is written for the user."""

    def __init__(
        self,
        message: str,
        *,
        kind: str = "error",
        status: int | None = None,
        issues: list[Issue] | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind  # unreachable | timeout | invalid | unavailable | error
        self.status = status
        self.issues = issues or []
        self.request_id = request_id


def _url(path: str) -> str:
    return get_ui_settings().api_url.rstrip("/") + path


def _request(method: str, path: str, *, timeout: float, json: Any = None) -> dict[str, Any]:
    try:
        response = httpx.request(method, _url(path), json=json, timeout=timeout)
    except httpx.TimeoutException as e:
        raise ApiError(
            "The request took too long. The AI may be busy; please try again.", kind="timeout"
        ) from e
    except httpx.HTTPError as e:  # connection refused, DNS, etc.
        raise ApiError(
            "The recommendation service is unavailable right now. Please try again in a moment.",
            kind="unreachable",
        ) from e

    try:
        body = response.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}

    if response.is_success:
        return body

    request_id = body.get("request_id") or response.headers.get("x-request-id")
    if response.status_code == 422:
        issues = [
            Issue(str(i.get("field", "")), str(i.get("message", "")), [str(s) for s in i.get("suggestions") or []])
            for i in body.get("issues") or []
            if isinstance(i, dict)
        ]
        raise ApiError(
            body.get("message") or "Some preferences are invalid.",
            kind="invalid",
            status=422,
            issues=issues,
            request_id=request_id,
        )
    if response.status_code == 503:
        raise ApiError(
            body.get("message") or "The service is temporarily unavailable. Please try again later.",
            kind="unavailable",
            status=503,
            request_id=request_id,
        )
    raise ApiError(
        "Something went wrong on our side. Please try again.",
        status=response.status_code,
        request_id=request_id,
    )


def get_meta() -> dict[str, Any]:
    """Locations, cuisines and budget bands for the input widgets."""
    return _request("GET", "/meta", timeout=get_ui_settings().meta_timeout_s)


def recommend(preferences: dict[str, Any]) -> dict[str, Any]:
    """POST /recommendations."""
    return _request("POST", "/recommendations", json=preferences, timeout=get_ui_settings().ui_request_timeout_s)
