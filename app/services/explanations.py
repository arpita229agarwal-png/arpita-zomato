"""Templated explanations for the fallback path (no LLM).

Used when the LLM is unavailable or returns nothing usable, for example:
    "Rated 4.4 (2,310 votes), serves Italian, about ₹1,200 for two."

Every phrase is built only from dataset fields, and a phrase is dropped cleanly
when its field is missing: never "None votes" or "₹nan" (edge case P2-60).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

MAX_CUISINES_SHOWN = 3


def _missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        return isinstance(value, float) and math.isnan(value)
    except TypeError:
        return False


def format_rupees(amount: int | float) -> str:
    """₹ with plain thousands commas, used consistently (P2-61): ₹1,200."""
    return f"₹{int(round(amount)):,}"


def _join_and(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _rating_phrase(row: Mapping[str, Any]) -> str:
    rating = row.get("rating")
    if _missing(rating):
        return "New, not yet rated" if bool(row.get("is_new")) else "Not yet rated"
    phrase = f"Rated {float(rating):.1f}"
    votes = row.get("votes")
    if not _missing(votes) and int(votes) > 0:
        votes = int(votes)
        phrase += f" ({votes:,} {'vote' if votes == 1 else 'votes'})"
    return phrase


def _cuisine_phrase(row: Mapping[str, Any], wanted: frozenset[str]) -> str | None:
    cuisines = row.get("cuisines")
    if cuisines is None:
        return None
    cuisines = [c for c in list(cuisines) if c]
    if not cuisines:
        return None
    # Lead with the cuisines the user asked for; otherwise show the first few.
    matching = [c for c in cuisines if c.casefold() in wanted]
    shown = (matching or cuisines)[:MAX_CUISINES_SHOWN]
    return f"serves {_join_and(shown)}"


def _cost_phrase(row: Mapping[str, Any]) -> str | None:
    cost = row.get("cost_for_two")
    if _missing(cost):
        return None
    return f"about {format_rupees(cost)} for two"


def fallback_highlights(row: Mapping[str, Any], wanted_cuisines: Iterable[str] = ()) -> list[str]:
    """Short labels from the data, e.g. ["Italian", "4.4★", "₹1,200 for two", "Table booking"]."""
    wanted = frozenset(c.casefold() for c in wanted_cuisines)
    labels: list[str] = []
    cuisines = [c for c in list(row.get("cuisines") if row.get("cuisines") is not None else []) if c]
    matching = [c for c in cuisines if c.casefold() in wanted]
    if matching or cuisines:
        labels.append((matching or cuisines)[0])
    rating = row.get("rating")
    if not _missing(rating):
        labels.append(f"{float(rating):.1f}★")
    elif bool(row.get("is_new")):
        labels.append("New")
    cost = row.get("cost_for_two")
    if not _missing(cost):
        labels.append(f"{format_rupees(cost)} for two")
    if bool(row.get("book_table")):
        labels.append("Table booking")
    elif bool(row.get("online_order")):
        labels.append("Online ordering")
    return labels


def fallback_explanation(row: Mapping[str, Any], wanted_cuisines: Iterable[str] = ()) -> str:
    """One-sentence explanation of a restaurant from its data fields.

    `row` can be a pandas Series or a dict. `wanted_cuisines` are the cuisines
    the user asked for (any case); matching ones are mentioned first.
    """
    wanted = frozenset(c.casefold() for c in wanted_cuisines)
    phrases = [_rating_phrase(row), _cuisine_phrase(row, wanted), _cost_phrase(row)]
    return ", ".join(p for p in phrases if p) + "."
