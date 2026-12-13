"""Phase 2 exit check: run hand-picked preference sets against the real dataset.

Run:  python -m scripts.try_filters
Prints the candidates, notes and timing for each set. No LLM involved.
"""

import sys
import time

from app.data.repository import get_repository
from app.models.request import PreferenceError, Preferences, resolve_preferences
from app.services.explanations import fallback_explanation
from app.services.filter_service import select_candidates

PREFERENCE_SETS = [
    {"location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"], "min_rating": 4.0},
    {"location": "Koramangala 5th Block", "budget": "low", "cuisines": ["South Indian"], "min_rating": 4.0},
    {"location": "Whitefield", "cuisines": ["Chinese"], "min_rating": 4.5},
    {"location": "BTM", "budget": "high", "min_rating": 4.0},
    {"location": "Jayanagar", "cuisines": ["Japanese"], "min_rating": 3.5, "budget": "low"},
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # ₹ on Windows consoles
    repo = get_repository()
    vocab = dict(
        locations=repo.locations(),
        cuisines=repo.cuisines(),
        city=repo.city,
        popular_locations=repo.popular_locations(),
    )
    for raw in PREFERENCE_SETS:
        print(f"\n=== {raw}")
        try:
            prefs = resolve_preferences(Preferences(**raw), **vocab)
        except PreferenceError as e:
            print(f"  422: {e}")
            continue
        start = time.perf_counter()
        result = select_candidates(repo.all(), prefs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"  matches={result.total_matches}  candidates={len(result.candidates)}  {elapsed_ms:.1f} ms")
        for note in [*prefs.notes, *result.notes]:
            print(f"  note: {note}")
        for i, (_, row) in enumerate(result.candidates.head(prefs.top_n).iterrows(), 1):
            print(f"  {i}. {row['name']} [tier {row['match_tier']}] {fallback_explanation(row, prefs.cuisines)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
