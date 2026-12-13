"""Builds the system prompt and the user message (architecture.md §4.5, §6.2, §6.3).

The system prompt is a fixed file, identical for every request, so it can
benefit from prompt caching. Everything that varies goes in the user message.

Candidates are shown to the model with short ids ("c1", "c2", ... in pre-ranked
order) instead of the dataset's hash ids. In the first eval run the model
mis-copied hash ids such as "r_cb2492acdc9c": it invented readable ones
("r_biergarten") and attached explanations to the wrong id. `prompt_ids()` maps
the short ids back.

All values taken from the data or typed by the user are JSON-encoded, with "<"
escaped as \\u003c. Text such as "</candidates>" in a restaurant name or in the
user's free text can therefore never close a tag early (edge cases P3-01, P3-02).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from app.models.request import ResolvedPreferences
from app.services.explanations import format_rupees
from app.services.filter_service import FilterResult

SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "system.txt"

# Candidate fields the model needs (§4.5). Anything else stays out of the prompt.
CANDIDATE_FIELDS = (
    "id", "name", "location", "cuisines", "rating", "votes", "cost_for_two", "rest_type",
    "online_order", "book_table", "categories", "dish_liked",
)

EXTRAS_REMINDER = (
    "The candidate data cannot confirm ambience, vibe, noise, space, family appeal or service speed. "
    'Where the additional preferences ask for these, say what the data suggests using "may" or "likely" '
    '(for example "as a Quick Bites spot it is likely to be quick"); never state them as fact.'
)

DEFAULT_BUDGET_BANDS: dict[str, list[int | None]] = {
    "low": [0, 500],
    "medium": [501, 1500],
    "high": [1501, None],
}


@lru_cache(maxsize=1)
def system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")


def _safe_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def _plain(value: Any) -> Any:
    """Convert pandas/numpy values to plain JSON-friendly Python values."""
    if value is None or value is pd.NA:
        return None
    if hasattr(value, "tolist"):  # numpy arrays and scalars
        value = value.tolist()
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def prompt_ids(candidates: pd.DataFrame) -> dict[str, str]:
    """Short prompt id → dataset id, in candidate order: {"c1": "r_9076df3bdf51", ...}."""
    return {f"c{i}": rid for i, rid in enumerate(candidates["id"], 1)}


def candidate_record(row: pd.Series, prompt_id: str | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for name in CANDIDATE_FIELDS:
        if name == "id" and prompt_id is not None:
            record["id"] = prompt_id
            continue
        value = _plain(row.get(name))
        if value is None or value == []:
            continue  # leave out empty fields rather than sending null noise
        record[name] = value
    if record.get("rating") is None and bool(row.get("is_new")):
        record["new_restaurant"] = True
    record["exact_match"] = int(row.get("match_tier", 0)) == 0
    return record


def _budget_line(budget: str | None, bands: dict[str, list[int | None]]) -> str:
    if not budget:
        return "any"
    low, high = bands.get(budget, DEFAULT_BUDGET_BANDS[budget])
    if high is None:
        return f"{budget} (over {format_rupees((low or 1) - 1)} for two)"
    return f"{budget} ({format_rupees(low)}-{format_rupees(high)} for two)"


def build_user_message(
    prefs: ResolvedPreferences,
    result: FilterResult,
    budget_bands: dict[str, list[int | None]] | None = None,
) -> str:
    bands = budget_bands or DEFAULT_BUDGET_BANDS
    location = prefs.location or f"anywhere in {prefs.city}"
    cuisines = ", ".join(prefs.cuisines) if prefs.cuisines else "any"
    extras = _safe_json(prefs.extras) if prefs.extras else "none"

    lines = [
        "<user_preferences>",
        f"location: {location}",
        f"budget: {_budget_line(prefs.budget, bands)}",
        f"cuisines: {cuisines}",
        f"minimum_rating: {prefs.min_rating:g}",
        f"additional_preferences: {extras}",
        f"number_of_results: {prefs.top_n}",
        "</user_preferences>",
        "",
    ]
    if prefs.extras:
        # Restated next to the user's words: in the first eval runs the system-prompt rule
        # alone was ignored when the user asked for a vibe or for speed.
        lines += ["<reminder>", EXTRAS_REMINDER, "</reminder>", ""]
    lines += [
        "<relaxed_filters>",
    ]
    if result.relaxations:
        lines += [f"- {r.tried}" for r in result.relaxations]
    else:
        lines.append("none")
    lines += ["</relaxed_filters>", "", "<candidates>", "["]
    records = [
        _safe_json(candidate_record(row, f"c{i}")) for i, (_, row) in enumerate(result.candidates.iterrows(), 1)
    ]
    lines.append(",\n".join(records))
    lines += ["]", "</candidates>"]
    return "\n".join(lines)
