"""Builders for small synthetic restaurant DataFrames in the clean schema."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from app.models.request import Preferences, ResolvedPreferences, resolve_preferences


def _band(cost: int | None) -> str | None:
    if cost is None:
        return None
    return "low" if cost <= 500 else "medium" if cost <= 1500 else "high"


def restaurant(
    name: str,
    *,
    location: str = "Indiranagar",
    cuisines: tuple[str, ...] = ("North Indian",),
    cost: int | None = 800,
    rating: float | None = 4.0,
    votes: int = 100,
    is_new: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    row = {
        "id": "r_" + hashlib.sha1(f"{name}|{location}".encode()).hexdigest()[:12],
        "name": name,
        "location": location,
        "location_norm": location.casefold(),
        "areas": np.array([location], dtype=object),
        "address": f"1 Main Road, {location}",
        "cuisines": np.array(list(cuisines), dtype=object),
        "cuisines_norm": np.array([c.casefold() for c in cuisines], dtype=object),
        "cost_for_two": cost,
        "budget_band": _band(cost),
        "rating": np.nan if rating is None else rating,
        "is_new": is_new,
        "votes": votes,
        "rest_type": "Casual Dining",
        "online_order": True,
        "book_table": False,
        "categories": np.array(["Dine-out"], dtype=object),
        "dish_liked": None,
    }
    row.update(extra)
    return row


def frame(*rows: dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))
    df["cost_for_two"] = df["cost_for_two"].astype("Int64")
    df["rating"] = df["rating"].astype(float)
    return df


def resolve(df: pd.DataFrame, **prefs: Any) -> ResolvedPreferences:
    """Resolve preferences against the vocabulary of a synthetic frame."""
    locations = sorted(df["location"].unique())
    cuisines = sorted({c for cs in df["cuisines"] for c in cs})
    return resolve_preferences(Preferences(**prefs), locations=locations, cuisines=cuisines)
