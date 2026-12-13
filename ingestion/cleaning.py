"""Pure functions that parse and normalize raw Zomato values.

Every function accepts messy input (None, NaN, numbers, odd strings) and never raises
on bad data: it returns None (or a safe default) instead. Edge-case IDs refer to edge-case.md.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

_WS = re.compile(r"\s+")
_RATING = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*(?:/\s*5)?\s*$")
_C1_CONTROLS = re.compile(r"[\x80-\x9f]")


def is_missing(value: Any) -> bool:
    """True for None, NaN and pandas NA."""
    if value is None:
        return True
    try:
        return bool(value != value)  # NaN / NA are not equal to themselves
    except (TypeError, ValueError):
        return False


def fix_encoding(text: Any) -> Any:
    """Repair text that was UTF-8 encoded and wrongly decoded as Latin-1, possibly many times.

    "CafÃÂÃÂ...©" -> "Café". Leftover Windows-1252 control characters (smart quotes, \\x91/\\x92)
    are mapped to their real characters. Non-strings are returned unchanged. (P1-46)
    """
    if not isinstance(text, str):
        return text
    s = text
    for _ in range(10):
        try:
            repaired = s.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        if repaired == s:
            break
        s = repaired

    def _cp1252(m: re.Match) -> str:
        try:
            return m.group().encode("latin-1").decode("cp1252")
        except UnicodeDecodeError:
            return ""

    return _C1_CONTROLS.sub(_cp1252, s)


def clean_text(value: Any) -> str | None:
    """Repair encoding, trim, collapse internal whitespace. Empty -> None."""
    if is_missing(value):
        return None
    s = _WS.sub(" ", fix_encoding(str(value))).strip()
    return s or None


def norm_key(value: Any) -> str:
    """Lowercase, whitespace-collapsed form used for matching and hashing."""
    return (clean_text(value) or "").lower()


def parse_rating(value: Any) -> tuple[float | None, bool]:
    """Parse a raw rating into (rating, is_new).

    "4.1/5" / "4.1 /5" / " 4.1/5 " -> (4.1, False)       P1-10, P1-11
    "NEW" (any case)               -> (None, True)       P1-12
    "-", "", None, NaN             -> (None, False)      P1-13
    "4" / "4/5"                    -> (4.0, False)       P1-14
    out of range, garbage          -> (None, False)      P1-15, P1-18
    "4,1/5"                        -> (4.1, False)       P1-16
    4.1 (number)                   -> (4.1, False)       P1-17
    """
    if is_missing(value):
        return None, False
    if isinstance(value, bool):
        return None, False
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        s = str(value).strip()
        if s.upper() == "NEW":
            return None, True
        m = _RATING.match(s)
        if not m:
            return None, False
        number = float(m.group(1).replace(",", "."))
    if math.isnan(number) or not 0 <= number <= 5:
        return None, False
    return round(number, 1), False


def parse_cost(value: Any) -> int | None:
    """Parse cost for two into whole rupees.

    "1,200" -> 1200, "800" -> 800, "₹1,200" / "Rs. 1200" -> 1200, "1200.0" -> 1200   P1-20..23, P1-26
    "", None, NaN, "0", negatives, garbage -> None                                   P1-22, P1-24
    """
    if is_missing(value) or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        s = str(value).strip().replace(",", "")
        if s.startswith("-"):
            return None
        m = re.search(r"\d+(?:\.\d+)?", s)
        if not m:
            return None
        number = float(m.group())
    if math.isnan(number) or number <= 0:
        return None
    return int(round(number))


def budget_band(cost: int | None, low_max: int, medium_max: int) -> str | None:
    """Map cost for two to a band. Upper bounds are inclusive (P1-30..34).

    cost <= low_max -> "low"; cost <= medium_max -> "medium"; above -> "high"; None -> None.
    """
    if cost is None or is_missing(cost):
        return None
    if cost <= low_max:
        return "low"
    if cost <= medium_max:
        return "medium"
    return "high"


def split_list(value: Any) -> list[str]:
    """Split a comma-separated field into trimmed, de-duplicated (case-insensitive) items,
    keeping first-seen order and display casing. Empty items are dropped. (P1-40..43)
    """
    text = clean_text(value)
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for part in text.split(","):
        item = part.strip()
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def parse_yes_no(value: Any) -> bool:
    """"Yes"/"yes"/True -> True; anything else, including missing -> False. (P1-63)"""
    if isinstance(value, bool):
        return value
    return norm_key(value) in {"yes", "y", "true", "1"}


def parse_votes(value: Any) -> int:
    """Votes as a non-negative int; missing or non-numeric -> 0. (P1-62)"""
    if is_missing(value) or isinstance(value, bool):
        return 0
    try:
        n = int(float(str(value).replace(",", "").strip()))
    except ValueError:
        return 0
    return max(n, 0)


def truncate_words(value: Any, max_chars: int) -> str | None:
    """Trim text to at most max_chars, cutting at a word or comma boundary. (P1-64)"""
    text = clean_text(value)
    if text is None or len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    boundary = max(cut.rfind(","), cut.rfind(" "))
    if boundary > 0:
        cut = cut[:boundary]
    return cut.rstrip(" ,") + "…"


def make_id(name: Any, address: Any) -> str:
    """Stable ID from normalized name + address, so spacing/case differences hash the same. (P1-48)"""
    key = f"{norm_key(name)}|{norm_key(address)}"
    return "r_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
