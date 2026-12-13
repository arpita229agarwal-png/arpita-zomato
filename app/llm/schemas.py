"""What the LLM must return (architecture.md §4.6).

The Pydantic models validate the reply leniently: optional parts default to
empty and extra fields are ignored, so a nearly-right reply in JSON object mode
still parses. The JSON schema sent to Groq is strict instead (every field
required, no extra properties), as Groq's strict structured-output mode demands.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RankedItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # The name comes first so the model commits to which restaurant it is writing
    # about before the id and the explanation; grounding checks the two agree.
    name: str = Field("", description='The candidate\'s "name", copied exactly.')
    id: str = Field(description='The candidate\'s "id" (such as "c3"), copied exactly.')
    rank: int = Field(0, description="1 = best fit.")
    explanation: str = Field(
        "", description="1-3 sentences to the user linking this restaurant's data to their preferences."
    )
    match_highlights: list[str] = Field(
        default_factory=list, description='2-4 short labels taken from the data, e.g. "Italian", "4.4★".'
    )


class RankedRecommendations(BaseModel):
    model_config = ConfigDict(extra="ignore")

    recommendations: list[RankedItem] = Field(default_factory=list)
    summary: str = Field("", description="2-3 sentences comparing the top choices.")


def _make_strict(node: Any) -> None:
    """In place: every object requires all its properties and allows no others."""
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            node["required"] = list(node["properties"])
            node["additionalProperties"] = False
            for prop in node["properties"].values():
                prop.pop("default", None)
        for value in node.values():
            _make_strict(value)
    elif isinstance(node, list):
        for item in node:
            _make_strict(item)


def strict_json_schema() -> dict[str, Any]:
    """JSON schema for Groq's `response_format` in strict mode."""
    schema = copy.deepcopy(RankedRecommendations.model_json_schema())
    _make_strict(schema)
    return schema
