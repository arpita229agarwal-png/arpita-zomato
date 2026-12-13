"""Short prompt ids, id/name agreement and explanation attribution.

Found in the first live eval run: with hash ids the model invented ids
("r_biergarten") and put one restaurant's explanation on another's card.
"""

from app.llm.schemas import RankedItem, RankedRecommendations, strict_json_schema
from app.services import names
from tests.eval import checks
from tests.test_recommendation_service import ID, run

# Pre-ranked order for Indiranagar + Italian: Alpha (4.6), Bravo (4.4), Charlie (4.2).


def picks(*items, summary="Fine."):
    return RankedRecommendations(
        recommendations=[RankedItem(id=i, name=n, rank=k, explanation=e) for k, (i, n, e) in enumerate(items, 1)],
        summary=summary,
    )


def test_prompt_uses_short_ids_and_schema_asks_for_name():
    resp, llm = run(picks(("c1", "Alpha", "Alpha is great.")))
    assert '"id":"c1","name":"Alpha"' in llm.calls[0] and ID["Alpha"] not in llm.calls[0]
    assert resp.recommendations[0].id == ID["Alpha"]
    item = strict_json_schema()["$defs"]["RankedItem"]
    assert list(item["properties"])[:2] == ["name", "id"] and "name" in item["required"]


def test_short_ids_map_back_in_model_order():
    resp, _ = run(picks(("c3", "Charlie", "C."), ("C1", "Alpha", "A."), ("c2", "", "B.")))
    assert [r.name for r in resp.recommendations] == ["Charlie", "Alpha", "Bravo"]
    assert all(r.ai_generated for r in resp.recommendations)


def test_name_wins_when_id_points_elsewhere():
    resp, _ = run(picks(("c1", "Charlie", "Charlie has the cheapest Italian."), ("c2", "Bravo", "Bravo.")), top_n=2)
    first = resp.recommendations[0]
    assert (first.name, first.explanation) == ("Charlie", "Charlie has the cheapest Italian.")


def test_unknown_id_is_rescued_by_a_unique_name():
    resp, _ = run(picks(("r_charlie", "Charlie", "Charlie."), ("c1", "Alpha", "Alpha.")), top_n=2)
    assert [r.name for r in resp.recommendations] == ["Charlie", "Alpha"]
    assert resp.meta.dropped_ids == 0


def test_unknown_id_and_unknown_name_is_dropped():
    resp, _ = run(picks(("c99", "Golden Dragon Palace", "Best ever."), ("c1", "Alpha", "Alpha.")), top_n=2)
    assert [r.name for r in resp.recommendations][0] == "Alpha"
    assert "Golden Dragon Palace" not in {r.name for r in resp.recommendations}
    assert resp.meta.dropped_ids == 1


def test_real_dataset_ids_still_accepted():
    resp, _ = run(picks((ID["Bravo"], "", "Bravo.")), top_n=1)
    assert resp.recommendations[0].name == "Bravo"


def test_explanation_about_another_restaurant_is_replaced():
    resp, _ = run(picks(("c1", "Alpha", "Charlie is rated 4.2★ and cheap."), ("c2", "Bravo", "Bravo beats Charlie.")), top_n=2)
    alpha, bravo = resp.recommendations
    assert not alpha.ai_generated and "Charlie" not in alpha.explanation
    assert bravo.ai_generated and bravo.explanation == "Bravo beats Charlie."  # names itself too: a comparison


def test_name_helpers():
    assert names.mentions("Tipsy Bull offers a lively bar", "Tipsy Bull - The Bar Exchange")
    assert names.mentions("Asia Kitchen has 4.9★", "Asia Kitchen By Mainland China")
    assert not names.mentions("a cozy kitchen", "Asia Kitchen By Mainland China")
    assert names.same_restaurant("Truffles", "Truffles")
    assert names.same_restaurant("Asia Kitchen", "Asia Kitchen By Mainland China")
    assert not names.same_restaurant("Burma Burma", "Tipsy Bull - The Bar Exchange")
    assert names.others_described("Burma Burma has a 4.7★ rating.", "Tipsy Bull - The Bar Exchange",
                                  ["Burma Burma", "Chianti"]) == ["Burma Burma"]
    assert names.normalize("fast‑service") == "fast-service"


def test_unsupported_claim_check_handles_unicode_hyphens_and_echoes():
    assert checks.unsupported_claims("Its fast‑service style works well for quick family meals.")
    assert checks.unsupported_claims("A pub-style venue with a bustling vibe.")
    assert not checks.unsupported_claims("Listed as Quick Bites, which fits your quick‑service need.")
    assert not checks.unsupported_claims("It matches your desire for a lively bar vibe.")


def test_reminder_only_when_the_user_gave_extras():
    _, plain = run(picks(("c1", "Alpha", "A.")))
    _, extras = run(picks(("c1", "Alpha", "A.")), extras="lively and quick")
    assert "<reminder>" not in plain.calls[0]
    assert "<reminder>" in extras.calls[0] and "never state them as fact" in extras.calls[0]


def test_negations_are_not_claims():
    assert not checks.unsupported_claims("Quick service isn't indicated, as it has no online ordering.")
