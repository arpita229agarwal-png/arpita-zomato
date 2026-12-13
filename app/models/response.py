"""Recommendation response (architecture.md §5.2, §7).

Facts (name, cuisines, rating, cost...) always come from the dataset. Only
`rank`, `explanation`, `match_highlights` and `summary` come from the LLM, and
only when `ai_generated` / `meta.llm_used` say so.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Recommendation(BaseModel):
    rank: int
    id: str
    name: str
    cuisines: list[str]
    rating: float | None
    votes: int
    is_new: bool = False
    cost_for_two: int | None
    location: str
    address: str | None = None
    rest_type: str | None = None
    explanation: str
    match_highlights: list[str] = Field(default_factory=list)
    ai_generated: bool  # False = templated explanation (fallback or top-up)
    exact_match: bool  # False = included only after relaxing a filter


class ResponseMeta(BaseModel):
    candidates_considered: int  # restaurants sent to the LLM (or ranked by the fallback)
    total_matches: int  # matches before trimming to CANDIDATE_K
    llm_used: bool
    model: str | None = None
    latency_ms: int
    fallback_reason: str | None = None  # why templated results were returned
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    relaxations: list[str] = Field(default_factory=list)  # filters loosened: "rating", "cuisine", "budget"
    dropped_ids: int = 0  # LLM picks discarded because their id was not a candidate (or repeated)
    cached: bool = False  # served from the response cache


class RecommendationResponse(BaseModel):
    recommendations: list[Recommendation]
    summary: str | None = None
    notes: list[str] = Field(default_factory=list)
    meta: ResponseMeta
