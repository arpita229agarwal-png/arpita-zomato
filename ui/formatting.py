"""Text helpers for the Streamlit UI.

Rules (edge cases P4-26, P4-27, X-02):
- Missing values read "Not available": never None, nan or null.
- Every value from the data, the user or the LLM is escaped before it goes into
  Streamlit markdown, so names like "*Cafe_Mocha*", a "$" in an explanation
  (Streamlit renders $...$ as maths) or "<script>" in extras show as plain text.
  HTML is never enabled.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

NOT_AVAILABLE = "Not available"

# All ASCII punctuation markdown or Streamlit gives meaning to; escaping any
# ASCII punctuation with a backslash is always allowed in CommonMark.
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:=^&\"'])")


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def md_escape(text: Any) -> str:
    """Make any text safe to show literally inside st.markdown."""
    if _missing(text):
        return ""
    return _MD_SPECIAL.sub(r"\\\1", " ".join(str(text).split()))


def badge(label: str, color: str = "gray", icon: str | None = None) -> str:
    """Streamlit markdown badge with a literal label and an optional Material icon name."""
    prefix = f":material/{icon}: " if icon else ""
    return f":{color}-badge[{prefix}{md_escape(label)}]"


def format_rupees(amount: Any) -> str:
    return f"₹{int(round(float(amount))):,}"


def format_cost(cost: Any) -> str:
    if _missing(cost):
        return NOT_AVAILABLE
    return f"{format_rupees(cost)} for two"


def format_rating(rating: Any, votes: Any = 0, is_new: bool = False) -> str:
    if _missing(rating):
        return "New, not yet rated" if is_new else NOT_AVAILABLE
    text = f"{float(rating):.1f}★"
    if not _missing(votes) and int(votes) > 0:
        n = int(votes)
        text += f" ({n:,} {'vote' if n == 1 else 'votes'})"
    return text


def format_cuisines(cuisines: Iterable[str] | None) -> str:
    items = [c for c in (cuisines or []) if c and not _missing(c)]
    return ", ".join(items) if items else NOT_AVAILABLE


def budget_label(band: str, bands: Mapping[str, list[int | None]] | None) -> str:
    """'Medium (₹501–₹1,500 for two)'; 'Any budget' for 'any'."""
    if band == "any":
        return "Any budget"
    name = band.capitalize()
    low, high = (list(bands.get(band) or []) + [None, None])[:2] if bands else (None, None)
    if high is None and low is not None:
        return f"{name} (over {format_rupees(low - 1 if low else 0)})"
    if low in (None, 0) and high is not None:
        return f"{name} (up to {format_rupees(high)})"
    if low is not None and high is not None:
        return f"{name} ({format_rupees(low)}–{format_rupees(high)})"
    return name


def query_summary(query: Mapping[str, Any], city: str) -> str:
    """One line describing a search, e.g. 'Indiranagar · Medium budget · Italian · rated 4.0+'."""
    parts = [str(query.get("location") or city)]
    if query.get("budget"):
        parts.append(f"{str(query['budget']).capitalize()} budget")
    parts.append(", ".join(query.get("cuisines") or []) or "any cuisine")
    if query.get("min_rating"):
        parts.append(f"rated {float(query['min_rating']):.1f}+")
    if query.get("extras"):
        parts.append(f'"{query["extras"]}"')
    return " · ".join(parts)
