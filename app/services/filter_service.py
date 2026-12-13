"""Deterministic filtering, pre-ranking and constraint relaxation (architecture.md §4.4).

Pipeline for one request:

1. Hard filters, in order: location → budget → cuisine (any-of) → min rating.
2. If fewer than `top_n` restaurants match, relax one step at a time until
   there are enough, keeping earlier relaxations:
     1. lower min rating by 0.5, not below 3.0 (skipped if already ≤ 3.0)
     2. drop the cuisine filter (skipped if no cuisine was asked for)
     3. widen the budget one band (skipped if no budget was set):
        low → low+medium, medium → all three, high → medium+high
   Location is never relaxed: it is the user's strongest constraint.
3. Rank: restaurants that met the stricter criteria come first (match tier 0
   = exact match, 1 = needed relaxation step 1, ...), then by pre-ranking score.
4. Keep the top `CANDIDATE_K` for the LLM.

Pre-ranking score (fixed scales, so a restaurant's score never depends on
which other restaurants matched, and no division by zero is possible):

    score = 0.7 * rating / 5  +  0.3 * min(1, log(1 + votes) / log(1 + 10,000))

The votes term stops a 5.0 from 3 votes outranking a 4.5 from 10,000 votes.
Unrated restaurants score as rating 0, so they sort last. Ties break on votes,
then name, then id, so output is fully deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from app.config import get_settings
from app.models.request import ResolvedPreferences

RATING_WEIGHT = 0.7
VOTES_WEIGHT = 0.3
VOTES_REFERENCE = 10_000  # votes at which the popularity term maxes out

RATING_RELAX_STEP = 0.5
RATING_RELAX_FLOOR = 3.0

WIDER_BUDGET: dict[str, frozenset[str]] = {
    "low": frozenset({"low", "medium"}),
    "medium": frozenset({"low", "medium", "high"}),
    "high": frozenset({"medium", "high"}),
}

_EPSILON = 1e-9  # ratings are stored to one decimal; guard float comparisons (P2-39)


@dataclass(frozen=True)
class Criteria:
    """The filters actually applied. `None` means "no filter"."""

    location_norm: str | None
    budget_bands: frozenset[str] | None
    cuisines_norm: frozenset[str] | None
    min_rating: float


@dataclass(frozen=True)
class Relaxation:
    code: str  # "rating" | "cuisine" | "budget"
    note: str  # shown to the user
    tried: str  # phrase for the "nothing found" message


@dataclass
class FilterResult:
    candidates: pd.DataFrame  # ranked; adds `score` and `match_tier` columns
    total_matches: int  # matches before trimming to CANDIDATE_K
    criteria: Criteria  # final criteria, after any relaxation
    relaxations: list[Relaxation] = field(default_factory=list)  # every step applied
    # User-facing notes: one per relaxation that some candidate relies on,
    # plus "only N matched" or "nothing matched" messages.
    notes: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return self.candidates.empty

    @property
    def relaxed(self) -> bool:
        return bool(self.relaxations)


def initial_criteria(prefs: ResolvedPreferences) -> Criteria:
    return Criteria(
        location_norm=prefs.location_norm,
        budget_bands=frozenset({prefs.budget}) if prefs.budget else None,
        cuisines_norm=prefs.cuisines_norm or None,
        min_rating=prefs.min_rating,
    )


def match_mask(df: pd.DataFrame, criteria: Criteria) -> pd.Series:
    """Boolean mask of rows meeting every filter in `criteria`."""
    mask = pd.Series(True, index=df.index)
    if criteria.location_norm is not None:
        mask &= df["location_norm"].eq(criteria.location_norm)
    if criteria.budget_bands is not None:
        mask &= df["budget_band"].isin(criteria.budget_bands)  # no cost → excluded (P2-37)
    if criteria.cuisines_norm:
        wanted = criteria.cuisines_norm
        rows = mask[mask].index  # only test cuisines on rows still in play
        hit = df.loc[rows, "cuisines_norm"].map(lambda cs: not wanted.isdisjoint(cs))
        mask &= hit.astype(bool).reindex(df.index, fill_value=False)
    if criteria.min_rating > 0:
        # Unrated restaurants (NaN) fail the comparison, so they are excluded (P2-36, P2-38).
        mask &= df["rating"].ge(criteria.min_rating - _EPSILON)
    return mask


def prerank_score(df: pd.DataFrame) -> pd.Series:
    rating = df["rating"].astype(float).fillna(0.0).clip(0.0, 5.0) / 5.0
    votes = df["votes"].astype(float).fillna(0.0).clip(lower=0.0)
    popularity = (np.log1p(votes) / math.log1p(VOTES_REFERENCE)).clip(upper=1.0)
    return RATING_WEIGHT * rating + VOTES_WEIGHT * popularity


def rank(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by match tier, then score, votes, name and id (deterministic)."""
    ranked = df.assign(score=prerank_score(df))
    if "match_tier" not in ranked.columns:
        ranked["match_tier"] = 0
    return ranked.sort_values(
        ["match_tier", "score", "votes", "name", "id"],
        ascending=[True, False, False, True, True],
        kind="mergesort",
    )


def _relaxation_plan(prefs: ResolvedPreferences) -> list[tuple[Relaxation, Callable[[Criteria], Criteria]]]:
    plan: list[tuple[Relaxation, Callable[[Criteria], Criteria]]] = []

    if prefs.min_rating > RATING_RELAX_FLOOR:  # P2-51
        lowered = max(RATING_RELAX_FLOOR, prefs.min_rating - RATING_RELAX_STEP)
        plan.append(
            (
                Relaxation(
                    "rating",
                    f"We lowered the minimum rating from {prefs.min_rating:.1f} to {lowered:.1f} to find more options.",
                    f"lowering the minimum rating to {lowered:.1f}",
                ),
                lambda c, lowered=lowered: replace(c, min_rating=lowered),
            )
        )

    if prefs.cuisines:  # P2-52
        label = " / ".join(prefs.cuisines) if len(prefs.cuisines) <= 3 else "your chosen cuisines"
        plan.append(
            (
                Relaxation(
                    "cuisine",
                    f"Not enough {label} restaurants matched, so we also included other cuisines.",
                    "including other cuisines",
                ),
                lambda c: replace(c, cuisines_norm=None),
            )
        )

    if prefs.budget:  # P2-53
        plan.append(
            (
                Relaxation(
                    "budget",
                    f"Some options are slightly outside your {prefs.budget} budget.",
                    "widening the budget",
                ),
                lambda c: replace(c, budget_bands=WIDER_BUDGET[prefs.budget]),
            )
        )
    return plan


def _relied_on(code: str, candidates: pd.DataFrame, prefs: ResolvedPreferences) -> bool:
    """Does any candidate fail the user's original constraint for this step?

    A step can be applied yet add nothing (e.g. no restaurants rated 3.5-4.0),
    and later steps' results may meet the original constraint anyway. Then a
    note would claim a change that didn't affect the results.
    """
    if code == "rating":
        return bool(candidates["rating"].lt(prefs.min_rating - _EPSILON).any())
    if code == "cuisine":
        wanted = prefs.cuisines_norm
        return bool(candidates["cuisines_norm"].map(lambda cs: wanted.isdisjoint(cs)).any())
    if code == "budget":
        return bool(candidates["budget_band"].ne(prefs.budget).any())
    return True


def _join_and(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def select_candidates(
    df: pd.DataFrame, prefs: ResolvedPreferences, *, candidate_k: int | None = None
) -> FilterResult:
    """Filter, relax if needed, rank, and keep the top `candidate_k` restaurants."""
    if candidate_k is None:
        candidate_k = get_settings().candidate_k

    criteria = initial_criteria(prefs)
    mask = match_mask(df, criteria)
    tier = pd.Series(0, index=df.index)
    applied: list[Relaxation] = []

    for relaxation, widen in _relaxation_plan(prefs):
        if int(mask.sum()) >= prefs.top_n:  # enough already (P2-31)
            break
        criteria = widen(criteria)
        applied.append(relaxation)
        widened = match_mask(df, criteria)  # relaxing only ever adds rows
        tier[widened & ~mask] = len(applied)
        mask = widened

    total = int(mask.sum())
    matched = df.loc[mask].assign(match_tier=tier[mask])
    candidates = rank(matched).head(candidate_k)

    notes: list[str]
    if total == 0:  # P2-33, P2-55: one note saying what was tried
        tried = f", even after {_join_and([r.tried for r in applied])}" if applied else ""
        notes = [f"No restaurants in {prefs.place_label} match your preferences{tried}. Try fewer filters."]
    else:
        # Only mention a relaxation if some candidate actually depends on it.
        notes = [r.note for r in applied if _relied_on(r.code, candidates, prefs)]
        if total < prefs.top_n:  # P2-32
            word = "restaurant" if total == 1 else "restaurants"
            notes.append(f"Only {total} {word} in {prefs.place_label} match your preferences.")

    return FilterResult(
        candidates=candidates,
        total_matches=total,
        criteria=criteria,
        relaxations=applied,
        notes=notes,
    )
