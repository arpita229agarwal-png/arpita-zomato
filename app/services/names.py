"""Matching restaurant names in model output (grounding; eval checks).

The model refers to restaurants by name in three places: the "name" field of
each pick, its explanation and the summary. Names in the data are often long
("Tipsy Bull - The Bar Exchange", "Asia Kitchen By Mainland China") and the
model shortens them, so a name also matches by its leading part.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

MIN_NAME_CHARS = 4  # shorter names ("Om", "Tea") match too much ordinary text

_HYPHENS = re.compile(r"[‐-―−]")
_SPLIT = re.compile(r"\s+(?:-|–|—|\||by)\s+|\s*\(", re.I)


def normalize(text: str) -> str:
    """Lowercase, unify hyphens and apostrophes, collapse spaces."""
    text = _HYPHENS.sub("-", str(text)).replace("’", "'").replace("`", "'")
    return " ".join(text.split()).casefold()


def variants(name: str) -> list[str]:
    """The full name, plus its leading part before " - ", " by " or "(" if long enough."""
    full = normalize(name)
    out = [full] if len(full) >= MIN_NAME_CHARS else []
    head = _SPLIT.split(full, maxsplit=1)[0].strip()
    if head != full and len(head) >= MIN_NAME_CHARS:
        out.append(head)
    return out


def _contains(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![\w']){re.escape(phrase)}(?![\w])", text) is not None


def mentions(text: str, name: str) -> bool:
    """Does the text name this restaurant?"""
    t = normalize(text)
    return any(_contains(t, v) for v in variants(name))


def same_restaurant(given: str, name: str) -> bool:
    """Is `given` (the model's "name" field) a way of writing `name`?"""
    g, n = normalize(given), normalize(name)
    if not g:
        return False
    if g == n:
        return True
    return any(v == g or (len(g) >= MIN_NAME_CHARS and v.startswith(g)) or _contains(g, v) for v in variants(name))


def others_described(text: str, own_name: str, other_names: Iterable[str]) -> list[str]:
    """Other restaurants the text names, when it doesn't name its own.

    An explanation that talks about "Burma Burma" on the card for "Tipsy Bull"
    was written for a different restaurant. One that names its own restaurant
    and compares it with another is fine.
    """
    if mentions(text, own_name):
        return []
    own = normalize(own_name)
    return [n for n in dict.fromkeys(other_names) if normalize(n) != own and mentions(text, n)]
