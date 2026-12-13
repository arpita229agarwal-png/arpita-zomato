"""Phase 3 live check: full recommendations from the real Groq model.

Run:  python -m scripts.try_llm            (the built-in preference sets)
      python -m scripts.try_llm 1          (just set number 1)
Each set makes one paid API call (a few thousand tokens).
"""

import logging
import sys

from app.data.repository import get_repository
from app.models.request import PreferenceError, Preferences
from app.services.recommendation_service import RecommendationService

PREFERENCE_SETS = [
    {"location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"], "min_rating": 4.0,
     "extras": "romantic dinner for two", "top_n": 3},
    {"location": "Koramangala 5th Block", "budget": "low", "cuisines": ["South Indian"], "min_rating": 4.0,
     "extras": "quick breakfast before work", "top_n": 3},
    {"location": "Whitefield", "cuisines": ["Chinese", "North Indian"], "min_rating": 4.0,
     "extras": "family dinner with kids, big group", "top_n": 3},
]


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="  [%(levelname)s] %(message)s")
    for name in ("httpx", "groq"):
        logging.getLogger(name).setLevel(logging.WARNING)

    sets = PREFERENCE_SETS
    if argv:
        sets = [PREFERENCE_SETS[int(argv[0]) - 1]]

    service = RecommendationService(get_repository())
    for raw in sets:
        print(f"\n=== {raw}")
        try:
            resp = service.recommend(Preferences(**raw))
        except PreferenceError as e:
            print(f"  422: {e}")
            continue
        m = resp.meta
        print(
            f"  llm_used={m.llm_used} model={m.model} latency={m.latency_ms} ms "
            f"tokens={m.prompt_tokens}/{m.completion_tokens} candidates={m.candidates_considered}"
            + (f" fallback={m.fallback_reason}" if m.fallback_reason else "")
        )
        for note in resp.notes:
            print(f"  note: {note}")
        for rec in resp.recommendations:
            rating = f"{rec.rating}★" if rec.rating is not None else "unrated"
            cost = f"₹{rec.cost_for_two:,}" if rec.cost_for_two is not None else "?"
            tag = "" if rec.ai_generated else " [template]"
            print(f"  {rec.rank}. {rec.name} | {', '.join(rec.cuisines)} | {rating} ({rec.votes}) | {cost} | {rec.rest_type}{tag}")
            print(f"     {rec.explanation}")
            print(f"     {rec.match_highlights}")
        if resp.summary:
            print(f"  summary: {resp.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
