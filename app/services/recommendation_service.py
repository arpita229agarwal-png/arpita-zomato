"""Orchestrates one recommendation request (architecture.md §4.7).

    resolve preferences → filter & pre-rank → build prompt → call LLM
    → ground the output → join facts from the dataset → response

Grounding rules (edge cases P3-20 to P3-31):
- The model sees short ids ("c1"...) and returns each pick's id and name. The
  id is mapped back to the dataset id. If the name belongs to a different
  candidate, the name wins (the model mixed up ids); if the id is unknown but
  the name matches exactly one candidate, that candidate is used.
- Keep only picks that resolve to a candidate; drop duplicates (first wins).
- An explanation that describes a different candidate and not its own
  restaurant is replaced with the templated one (ai_generated=False).
- Ranks are re-numbered by the order of the model's list; trimmed to top_n.
- If the model returns fewer than top_n usable items, top up from the
  pre-ranked candidates with templated explanations (marked ai_generated=False).
- Nothing usable at all → fallback.
- Every displayed fact comes from the dataset row, never from the model.

Fallback: if the LLM is unavailable or its output is unusable, return the top
`top_n` pre-ranked candidates with templated explanations and
`meta.llm_used = false`. With ENABLE_FALLBACK=false, raise instead (API: 503).
An unexpected exception from the LLM layer (a bug, an SDK change) is treated
the same way, so it never becomes a 500. When there are no candidates, the LLM
is not called at all.

Cache: successful AI responses are kept for CACHE_TTL_S, keyed by the
normalized preferences (case, spacing and cuisine order ignored), the model and
the dataset build date (P5-32, P5-33). Fallback responses are not cached, so
the next request tries the LLM again.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Hashable
from typing import Any

import pandas as pd

from app.config import Settings, get_settings
from app.data.repository import RestaurantStore
from app.llm.llm_service import LLMError, LLMResult, LLMService, LLMUnavailableError
from app.llm.prompt_builder import build_user_message, prompt_ids, system_prompt
from app.llm.schemas import RankedItem, RankedRecommendations
from app.models.request import Preferences, ResolvedPreferences, resolve_preferences
from app.models.response import Recommendation, RecommendationResponse, ResponseMeta
from app.services.cache import TTLCache
from app.services.explanations import fallback_explanation, fallback_highlights
from app.services.filter_service import FilterResult, select_candidates
from app.services.names import others_described, same_restaurant

log = logging.getLogger(__name__)

EXPLANATION_MAX_CHARS = 600
MAX_HIGHLIGHTS = 5
HIGHLIGHT_MAX_CHARS = 40
SUMMARY_MAX_CHARS = 1000
MIN_NAME_CHARS_TO_CHECK = 4  # shorter names match too much ordinary text


class RecommendationUnavailableError(RuntimeError):
    """The LLM failed and the fallback is disabled. Maps to HTTP 503."""


def _truncate(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + "…"


def _int_or_none(value: Any) -> int | None:
    return None if value is None or pd.isna(value) else int(value)


def _float_or_none(value: Any) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def resolve_pick(item: RankedItem, rows: dict[str, pd.Series], short_ids: dict[str, str]) -> str | None:
    """The dataset id a model pick refers to, or None if it can't be told."""
    raw = item.id.strip()
    rid = short_ids.get(raw.lower()) or (raw if raw in rows else None)
    given = item.name.strip()
    if not given or (rid is not None and same_restaurant(given, str(rows[rid]["name"]))):
        return rid
    by_name = [r for r, row in rows.items() if same_restaurant(given, str(row["name"]))]
    if len(by_name) == 1:
        if by_name[0] != rid:
            log.warning("LLM pick id %r with name %r: using the restaurant the name matches", raw, given)
        return by_name[0]
    if not by_name:
        return rid  # the name is garbled; trust a valid id (the explanation check still applies)
    return None  # id and name disagree, and the name fits several candidates


class RecommendationService:
    def __init__(
        self,
        repository: RestaurantStore,
        llm: LLMService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._repo = repository
        self._settings = settings or get_settings()
        self._llm = llm if llm is not None else LLMService(self._settings)
        self._cache: TTLCache[tuple[RecommendationResponse, list[str]]] = TTLCache(
            self._settings.cache_size, self._settings.cache_ttl_s
        )

    # --- public -----------------------------------------------------------

    @property
    def llm_available(self) -> bool:
        """True if an LLM is configured (API key present). Says nothing about reachability."""
        return bool(getattr(self._llm, "available", False))

    @property
    def llm_model(self) -> str:
        return getattr(self._llm, "model", None) or self._settings.llm_model

    def resolve(self, prefs: Preferences) -> ResolvedPreferences:
        """Match preferences to the data. Raises PreferenceError (HTTP 422)."""
        return resolve_preferences(
            prefs,
            locations=self._repo.locations(),
            cuisines=self._repo.cuisines(),
            city=self._repo.city,
            popular_locations=self._repo.popular_locations(),
        )

    def recommend(self, prefs: Preferences | ResolvedPreferences) -> RecommendationResponse:
        start = time.perf_counter()
        resolved = prefs if isinstance(prefs, ResolvedPreferences) else self.resolve(prefs)

        key = self._cache_key(resolved)
        hit = self._cache.get(key)
        if hit is not None:
            cached, filter_notes = hit
            meta = cached.meta.model_copy(
                update={"cached": True, "latency_ms": int((time.perf_counter() - start) * 1000)}
            )
            # Resolution notes ("you typed ...") belong to this request, not the cached one.
            return cached.model_copy(update={"notes": [*resolved.notes, *filter_notes], "meta": meta}, deep=True)

        result = select_candidates(self._repo.all(), resolved, candidate_k=self._settings.candidate_k)
        notes = [*resolved.notes, *result.notes]

        if result.is_empty:  # no LLM call for nothing (P2-33)
            return self._response([], None, notes, result, start, llm=None, fallback_reason=None)

        try:
            llm = self._llm.rank(system_prompt(), build_user_message(resolved, result, self._budget_bands()))
        except LLMError as e:
            return self._fallback(resolved, result, notes, start, e)
        except Exception as e:  # never let an LLM-layer bug become a 500
            log.exception("Unexpected error from the LLM layer")
            return self._fallback(resolved, result, notes, start, LLMError(f"unexpected {type(e).__name__}"))

        items, dropped = self._ground(llm.output, result, resolved)
        if not items:  # empty list, or every id invalid (P3-25, P3-26)
            return self._fallback(
                resolved, result, notes, start, LLMError("no usable recommendations in LLM output"), dropped=dropped
            )

        summary = self._checked_summary(llm.output.summary, items, result)
        response = self._response(items, summary, notes, result, start, llm=llm, fallback_reason=None, dropped=dropped)
        self._cache.put(key, (response.model_copy(deep=True), list(result.notes)))
        return response

    # --- internals --------------------------------------------------------

    @staticmethod
    def _checked_summary(summary: str, items: list[Recommendation], result: FilterResult) -> str | None:
        """The summary, unless it is blank or names a restaurant that isn't shown.

        After grounding drops an item (e.g. the model mistyped its id), the
        summary can still talk about that restaurant. A summary that contradicts
        the cards is worse than none, so it is hidden.
        """
        summary = _truncate(summary, SUMMARY_MAX_CHARS)
        if not summary:  # P3-31
            return None
        shown = {item.id for item in items}
        text = summary.casefold()
        for rid, name in zip(result.candidates["id"], result.candidates["name"]):
            if rid not in shown and len(name) >= MIN_NAME_CHARS_TO_CHECK and name.casefold() in text:
                log.warning("Hiding LLM summary: it mentions %r, which is not in the results", name)
                return None
        return summary

    def _budget_bands(self) -> dict[str, list[int | None]] | None:
        return getattr(self._repo, "budget_bands", None)

    def _cache_key(self, p: ResolvedPreferences) -> Hashable:
        extras = " ".join(p.extras.split()).casefold() if p.extras else None
        return (
            p.location_norm,
            p.budget,
            tuple(sorted(p.cuisines_norm)),
            round(p.min_rating, 2),
            extras,
            p.top_n,
            self.llm_model,
            getattr(self._repo, "built_at", None),
        )

    def clear_cache(self) -> None:
        self._cache.clear()

    def _ground(
        self, output: RankedRecommendations, result: FilterResult, prefs: ResolvedPreferences
    ) -> tuple[list[Recommendation], int]:
        """Grounded items, and how many of the model's picks were dropped (unknown or repeated ids)."""
        rows = {row["id"]: row for _, row in result.candidates.iterrows()}
        short_ids = prompt_ids(result.candidates)
        names = [str(row["name"]) for row in rows.values()]
        seen: set[str] = set()
        items: list[Recommendation] = []
        dropped_unknown: list[str] = []
        duplicates = 0

        for item in output.recommendations:
            rid = resolve_pick(item, rows, short_ids)
            if rid is None:
                dropped_unknown.append(item.id.strip())  # P3-20
                continue
            if rid in seen:  # P3-21
                duplicates += 1
                continue
            seen.add(rid)
            row = rows[rid]
            explanation = _truncate(item.explanation, EXPLANATION_MAX_CHARS)
            highlights = [
                _truncate(h, HIGHLIGHT_MAX_CHARS) for h in item.match_highlights if h and h.strip()
            ][:MAX_HIGHLIGHTS]
            others = others_described(explanation, str(row["name"]), names)
            if others:  # written for another restaurant: don't show it on this card
                log.warning("LLM explanation for %r describes %s; using the template", row["name"], others[:3])
                explanation, highlights = "", []
            ai = bool(explanation)
            if not explanation:  # P3-29
                explanation = fallback_explanation(row, prefs.cuisines)
                highlights = highlights or fallback_highlights(row, prefs.cuisines)
            items.append(self._item(row, len(items) + 1, explanation, highlights, ai_generated=ai))
            if len(items) == prefs.top_n:  # P3-23
                break

        if dropped_unknown:
            log.warning("Dropped %d LLM recommendation(s) with unknown ids: %s", len(dropped_unknown), dropped_unknown[:5])

        if items and len(items) < prefs.top_n:  # P3-22: top up from pre-ranked list
            for rid, row in rows.items():
                if len(items) == prefs.top_n:
                    break
                if rid not in seen:
                    seen.add(rid)
                    items.append(
                        self._item(
                            row,
                            len(items) + 1,
                            fallback_explanation(row, prefs.cuisines),
                            fallback_highlights(row, prefs.cuisines),
                            ai_generated=False,
                        )
                    )
        return items, len(dropped_unknown) + duplicates

    def _fallback(
        self,
        prefs: ResolvedPreferences,
        result: FilterResult,
        notes: list[str],
        start: float,
        error: LLMError,
        *,
        dropped: int = 0,
    ) -> RecommendationResponse:
        log.warning("Using fallback recommendations: %s: %s", error.reason, error)
        if not self._settings.enable_fallback:
            raise RecommendationUnavailableError(str(error)) from error
        items = [
            self._item(
                row,
                i,
                fallback_explanation(row, prefs.cuisines),
                fallback_highlights(row, prefs.cuisines),
                ai_generated=False,
            )
            for i, (_, row) in enumerate(result.candidates.head(prefs.top_n).iterrows(), 1)
        ]
        reason = "llm_not_configured" if isinstance(error, LLMUnavailableError) and not self._llm.available else error.reason
        return self._response(items, None, notes, result, start, llm=None, fallback_reason=reason, dropped=dropped)

    @staticmethod
    def _item(
        row: pd.Series, rank: int, explanation: str, highlights: list[str], *, ai_generated: bool
    ) -> Recommendation:
        cuisines = row.get("cuisines")
        return Recommendation(
            rank=rank,
            id=row["id"],
            name=row["name"],
            cuisines=[c for c in (list(cuisines) if cuisines is not None else []) if c],
            rating=_float_or_none(row.get("rating")),
            votes=_int_or_none(row.get("votes")) or 0,
            is_new=bool(row.get("is_new", False)),
            cost_for_two=_int_or_none(row.get("cost_for_two")),
            location=row["location"],
            address=row.get("address") if isinstance(row.get("address"), str) else None,
            rest_type=row.get("rest_type") if isinstance(row.get("rest_type"), str) else None,
            explanation=explanation,
            match_highlights=highlights,
            ai_generated=ai_generated,
            exact_match=int(row.get("match_tier", 0)) == 0,
        )

    def _response(
        self,
        items: list[Recommendation],
        summary: str | None,
        notes: list[str],
        result: FilterResult,
        start: float,
        *,
        llm: LLMResult | None,
        fallback_reason: str | None,
        dropped: int = 0,
    ) -> RecommendationResponse:
        return RecommendationResponse(
            recommendations=items,
            summary=summary,
            notes=notes,
            meta=ResponseMeta(
                candidates_considered=len(result.candidates),
                total_matches=result.total_matches,
                llm_used=llm is not None,
                model=llm.model if llm else None,
                latency_ms=int((time.perf_counter() - start) * 1000),
                fallback_reason=fallback_reason,
                prompt_tokens=llm.prompt_tokens if llm else None,
                completion_tokens=llm.completion_tokens if llm else None,
                relaxations=[r.code for r in result.relaxations],
                dropped_ids=dropped,
            ),
        )
