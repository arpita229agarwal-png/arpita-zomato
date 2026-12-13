"""Tests for the ingestion pipeline on small synthetic data (no network)."""

import json

import pandas as pd
import pytest

from app.config import Settings
from ingestion import build_dataset as bd
from ingestion.schema import CLEAN_COLUMNS, RAW_REQUIRED_COLUMNS


def raw_row(**overrides):
    row = {
        "name": "Jalsa",
        "address": "942, 21st Main Road, Banashankari, Bangalore",
        "location": "Banashankari",
        "listed_in(city)": "Banashankari",
        "listed_in(type)": "Buffet",
        "cuisines": "North Indian, Mughlai, Chinese",
        "approx_cost(for two people)": "800",
        "rate": "4.1/5",
        "votes": 775,
        "rest_type": "Casual Dining",
        "online_order": "Yes",
        "book_table": "Yes",
        "dish_liked": "Pasta, Lunch Buffet",
        "url": "https://example.com",
        "phone": "080 1234",
        "reviews_list": "[]",
        "menu_item": "[]",
    }
    row.update(overrides)
    return row


@pytest.fixture(autouse=True)
def small_min_rows(monkeypatch):
    monkeypatch.setattr(bd, "MIN_CLEAN_ROWS", 1)


def clean(rows, low=500, medium=1500):
    return bd.clean_dataframe(pd.DataFrame(rows), low, medium)


def test_output_has_clean_schema():
    df, report = clean([raw_row()])
    assert list(df.columns) == CLEAN_COLUMNS
    r = df.iloc[0]
    assert r["name"] == "Jalsa"
    assert r["rating"] == 4.1 and r["cost_for_two"] == 800 and r["budget_band"] == "medium"
    assert list(r["cuisines"]) == ["North Indian", "Mughlai", "Chinese"]
    assert list(r["cuisines_norm"]) == ["north indian", "mughlai", "chinese"]
    assert r["location_norm"] == "banashankari"
    assert bool(r["online_order"]) and bool(r["book_table"])
    assert report["clean_rows"] == 1


def test_duplicates_merged_keeping_most_votes():  # P1-60, P1-61
    rows = [
        raw_row(**{"listed_in(type)": "Buffet", "votes": 700, "rate": "4.0/5"}),
        raw_row(**{"listed_in(type)": "Delivery", "votes": 775, "rate": "4.1/5",
                   "listed_in(city)": "Jayanagar"}),
        raw_row(**{"listed_in(type)": "Delivery", "votes": 600}),
    ]
    df, report = clean(rows)
    assert len(df) == 1
    r = df.iloc[0]
    assert r["votes"] == 775 and r["rating"] == 4.1
    assert list(r["categories"]) == ["Buffet", "Delivery"]
    assert list(r["areas"]) == ["Banashankari", "Jayanagar"]
    assert report["duplicate_rows_merged"] == 2
    assert report["duplicate_groups_with_conflicts"] == 1


def test_duplicates_with_spacing_and_case_differences_merge():  # P1-48
    rows = [raw_row(), raw_row(name=" jalsa ", address="942,  21st Main Road, banashankari, Bangalore")]
    df, _ = clean(rows)
    assert len(df) == 1


def test_chain_branches_stay_separate():  # P1-47
    rows = [raw_row(name="Domino's", address="A road"), raw_row(name="Domino's", address="B road")]
    df, _ = clean(rows)
    assert len(df) == 2 and df["id"].nunique() == 2


def test_missing_name_dropped():  # P1-49
    df, report = clean([raw_row(), raw_row(name=None, address="X"), raw_row(name="  ", address="Y")])
    assert len(df) == 1 and report["dropped_missing_name"] == 2


def test_location_falls_back_to_area():  # P1-50
    df, report = clean([raw_row(location=None, **{"listed_in(city)": "BTM"})])
    assert df.iloc[0]["location"] == "BTM"
    assert report["location_filled_from_area"] == 1


def test_both_locations_missing_dropped():  # P1-51
    rows = [raw_row(), raw_row(name="Other", location=None, **{"listed_in(city)": None})]
    df, report = clean(rows)
    assert len(df) == 1 and report["dropped_missing_location"] == 1


def test_bad_values_become_null_and_are_counted():
    rows = [raw_row(rate="abc", **{"approx_cost(for two people)": "0"})]
    df, report = clean(rows)
    r = df.iloc[0]
    assert pd.isna(r["rating"]) and pd.isna(r["cost_for_two"]) and r["budget_band"] is None
    assert report["invalid_rating"] == 1 and report["invalid_cost"] == 1


def test_new_and_dash_ratings_not_counted_as_invalid():
    df, report = clean([raw_row(rate="NEW"), raw_row(name="B", rate="-")])
    assert report.get("invalid_rating", 0) == 0
    assert df.set_index("name").loc["Jalsa", "is_new"]


def test_garbled_name_repaired():
    df, report = clean([raw_row(name="CafÃ\x83Â\x83Ã\x82Â\x83Ã\x83Â\x82Ã\x82Â© Felix")])
    assert df.iloc[0]["name"] == "Café Felix"
    assert report["encoding_repaired_names"] == 1


def test_missing_required_column_fails():  # P1-03
    raw = pd.DataFrame([raw_row()]).drop(columns=["rate", "cuisines"])
    with pytest.raises(bd.SchemaError, match="rate"):
        bd.clean_dataframe(raw, 500, 1500)


def test_extra_columns_ignored():  # P1-04
    df, _ = clean([raw_row(new_column="x")])
    assert "new_column" not in df.columns


def test_too_few_rows_fails(monkeypatch):  # P1-67
    monkeypatch.setattr(bd, "MIN_CLEAN_ROWS", 5)
    with pytest.raises(bd.BuildError, match="Only 1 rows"):
        clean([raw_row()])


def test_output_is_deterministic():  # P1-07
    rows = [raw_row(name=n, address=f"{n} road", votes=v) for n, v in [("B", 5), ("A", 9), ("C", 1)]]
    df1, _ = clean(rows)
    df2, _ = clean(list(reversed(rows)))
    pd.testing.assert_frame_equal(df1, df2)


def test_budget_thresholds_from_settings():  # P1-35
    df, _ = clean([raw_row()], low=1000, medium=2000)
    assert df.iloc[0]["budget_band"] == "low"


# ---------------------------------------------------------------- end-to-end build with files


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        data_path=tmp_path / "processed" / "restaurants.parquet",
        metadata_path=tmp_path / "processed" / "metadata.json",
        raw_data_dir=tmp_path / "raw",
    )


def fake_raw():
    return pd.DataFrame(
        [raw_row(), raw_row(name="Truffles", address="Koramangala", location="Koramangala 5th Block",
                            cuisines="Cafe, American", rate="4.5/5", **{"approx_cost(for two people)": "1,600"})]
    )


def test_build_writes_parquet_metadata_and_snapshot(settings, monkeypatch):
    monkeypatch.setattr(bd, "download_raw", lambda raw_dir: fake_raw())
    meta = bd.build(settings, refresh=True)

    df = pd.read_parquet(settings.data_path)
    assert len(df) == 2 and list(df.columns) == CLEAN_COLUMNS

    saved = json.loads(settings.metadata_path.read_text(encoding="utf-8"))
    assert saved["row_count"] == 2 == meta["row_count"]
    assert saved["locations"] == ["Banashankari", "Koramangala 5th Block"]
    assert "Cafe" in saved["cuisines"] and "North Indian" in saved["cuisines"]
    assert saved["budget_bands"]["medium"] == [501, 1500]
    assert saved["city"] == "Bangalore"

    snapshot = settings.raw_data_dir / bd.RAW_SNAPSHOT_NAME
    assert snapshot.exists()
    assert "reviews_list" not in pd.read_parquet(snapshot).columns  # large columns dropped


def test_build_uses_snapshot_without_downloading(settings, monkeypatch):
    monkeypatch.setattr(bd, "download_raw", lambda raw_dir: fake_raw())
    bd.build(settings, refresh=True)

    def fail(raw_dir):
        raise AssertionError("should not download")

    monkeypatch.setattr(bd, "download_raw", fail)
    assert bd.build(settings)["row_count"] == 2


def test_download_failure_falls_back_to_snapshot(settings, monkeypatch):  # P1-01
    monkeypatch.setattr(bd, "download_raw", lambda raw_dir: fake_raw())
    bd.build(settings, refresh=True)

    def offline(raw_dir):
        raise ConnectionError("no internet")

    monkeypatch.setattr(bd, "download_raw", offline)
    assert bd.build(settings, refresh=True)["row_count"] == 2


def test_download_failure_without_snapshot_gives_clear_error(settings, monkeypatch):  # P1-01, P1-02
    def offline(raw_dir):
        raise ConnectionError("no internet")

    monkeypatch.setattr(bd, "download_raw", offline)
    with pytest.raises(RuntimeError, match="no cached copy"):
        bd.load_raw(settings, refresh=True)


def test_main_returns_error_code_on_failure(settings, monkeypatch):
    monkeypatch.setattr(bd, "get_settings", lambda: settings)
    monkeypatch.setattr(bd, "download_raw", lambda raw_dir: fake_raw().drop(columns=["rate"]))
    assert bd.main(["--refresh"]) == 1
    assert not settings.data_path.exists()  # nothing partial written


def test_failed_write_keeps_previous_file(settings, monkeypatch):  # P1-08
    monkeypatch.setattr(bd, "download_raw", lambda raw_dir: fake_raw())
    bd.build(settings, refresh=True)
    before = settings.data_path.read_bytes()

    def boom(path):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError):
        bd._atomic_write(settings.data_path, boom)
    assert settings.data_path.read_bytes() == before
    assert not list(settings.data_path.parent.glob("*.tmp"))


def test_required_columns_constant_matches_fixture():
    assert set(RAW_REQUIRED_COLUMNS) <= set(raw_row())
