"""Repository loading and vocabulary."""

import json

import pytest

from app.data.repository import DatasetNotFoundError, RestaurantRepository
from tests.helpers import frame, restaurant as r


@pytest.fixture
def df():
    return frame(
        r("A", location="Whitefield", cuisines=("North Indian", "Chinese")),
        r("B", location="Whitefield", cuisines=("Italian",)),
        r("C", location="BTM", cuisines=("Chinese",)),
        r("D", location="indiranagar", cuisines=("Cafe",)),
    )


def test_vocabulary(df):
    repo = RestaurantRepository(df)
    assert repo.locations() == ["BTM", "indiranagar", "Whitefield"]  # case-insensitive sort
    assert repo.cuisines() == ["Cafe", "Chinese", "Italian", "North Indian"]
    assert repo.popular_locations(2) == ["Whitefield", "BTM"]
    assert len(repo) == 4
    assert repo.city == "Bangalore"


def test_lists_are_copies(df):
    repo = RestaurantRepository(df)
    repo.locations().append("Nowhere")
    assert "Nowhere" not in repo.locations()


def test_missing_columns_rejected(df):
    with pytest.raises(ValueError, match="cuisines_norm"):
        RestaurantRepository(df.drop(columns=["cuisines_norm"]))


def test_from_files(tmp_path, df):
    data = tmp_path / "restaurants.parquet"
    meta = tmp_path / "metadata.json"
    df.to_parquet(data, index=False)
    meta.write_text(json.dumps({"city": "Bangalore", "built_at": "2026-12-13T00:00:00+00:00"}), encoding="utf-8")
    repo = RestaurantRepository.from_files(data, meta)
    assert len(repo) == 4
    assert repo.built_at == "2026-12-13T00:00:00+00:00"
    assert repo.cuisines() == ["Cafe", "Chinese", "Italian", "North Indian"]


def test_missing_metadata_is_fine(tmp_path, df):
    data = tmp_path / "restaurants.parquet"
    df.to_parquet(data, index=False)
    repo = RestaurantRepository.from_files(data, tmp_path / "nope.json")
    assert repo.built_at is None


def test_missing_dataset_has_helpful_error(tmp_path):
    with pytest.raises(DatasetNotFoundError, match="ingestion.build_dataset"):
        RestaurantRepository.from_files(tmp_path / "missing.parquet")
