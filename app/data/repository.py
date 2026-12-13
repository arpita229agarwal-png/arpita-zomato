"""Read-only access to the processed restaurant dataset (architecture.md §4.2).

The Parquet file is loaded once and kept in memory (about 12K rows). Services
depend on the small `RestaurantStore` interface, so the backing store can later
move to SQLite/DuckDB/Postgres without touching them.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from app.config import get_settings

DEFAULT_CITY = "Bangalore"

# Columns the services rely on. Loading fails fast if any is missing.
REQUIRED_COLUMNS = frozenset(
    {
        "id",
        "name",
        "location",
        "location_norm",
        "cuisines",
        "cuisines_norm",
        "cost_for_two",
        "budget_band",
        "rating",
        "is_new",
        "votes",
    }
)


class DatasetNotFoundError(RuntimeError):
    """The processed dataset has not been built yet."""


class RestaurantStore(Protocol):
    """What the service layer needs from a data source."""

    @property
    def city(self) -> str: ...

    def all(self) -> pd.DataFrame: ...

    def locations(self) -> list[str]: ...

    def cuisines(self) -> list[str]: ...

    def popular_locations(self, n: int = 5) -> list[str]: ...


class RestaurantRepository:
    """In-memory store backed by `restaurants.parquet` and `metadata.json`.

    `all()` returns the shared DataFrame without copying it, for speed.
    Callers must treat it as read-only.
    """

    def __init__(self, df: pd.DataFrame, metadata: dict[str, Any] | None = None) -> None:
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
        self._df = df.reset_index(drop=True)
        self._metadata = dict(metadata or {})

        locations = self._df["location"].dropna()
        self._locations = sorted(locations.unique().tolist(), key=str.casefold)
        counts = locations.value_counts()
        # Most restaurants first; ties broken by name so the order is stable.
        self._popular = sorted(counts.index.tolist(), key=lambda loc: (-counts[loc], loc.casefold()))
        self._cuisines = sorted(
            {c for cs in self._df["cuisines"] for c in cs if c}, key=str.casefold
        )

    @classmethod
    def from_files(cls, data_path: Path, metadata_path: Path | None = None) -> RestaurantRepository:
        data_path = Path(data_path)
        if not data_path.exists():
            raise DatasetNotFoundError(
                f"Dataset not found at {data_path}. Build it first: python -m ingestion.build_dataset"
            )
        df = pd.read_parquet(data_path)
        metadata: dict[str, Any] = {}
        if metadata_path is not None and Path(metadata_path).exists():
            metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        return cls(df, metadata)

    # --- RestaurantStore -------------------------------------------------

    @property
    def city(self) -> str:
        return self._metadata.get("city") or DEFAULT_CITY

    def all(self) -> pd.DataFrame:
        return self._df

    def locations(self) -> list[str]:
        """Neighbourhoods that have at least one restaurant, alphabetical."""
        return list(self._locations)

    def cuisines(self) -> list[str]:
        """Cuisines in display form (e.g. "North Indian"), alphabetical."""
        return list(self._cuisines)

    def popular_locations(self, n: int = 5) -> list[str]:
        """The `n` neighbourhoods with the most restaurants."""
        return self._popular[:n]

    # --- Extras for /health and /meta ------------------------------------

    @property
    def built_at(self) -> str | None:
        return self._metadata.get("built_at")

    @property
    def budget_bands(self) -> dict[str, list[int | None]] | None:
        return self._metadata.get("budget_bands")

    def __len__(self) -> int:
        return len(self._df)


@lru_cache(maxsize=1)
def get_repository() -> RestaurantRepository:
    """The app-wide repository, loaded on first use."""
    settings = get_settings()
    return RestaurantRepository.from_files(settings.data_path, settings.metadata_path)
