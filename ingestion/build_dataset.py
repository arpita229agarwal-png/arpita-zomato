"""Build the clean restaurant dataset (implementation-plan.md Phase 1).

Run:
    python -m ingestion.build_dataset            # use the cached raw snapshot if present
    python -m ingestion.build_dataset --refresh  # re-download from Hugging Face first

Outputs:
    data/processed/restaurants.parquet
    data/processed/metadata.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from app.config import Settings, get_settings
from ingestion import cleaning as c
from ingestion.schema import (
    CLEAN_COLUMNS,
    DATASET_NAME,
    DATASET_SPLIT,
    DISH_LIKED_MAX_CHARS,
    MIN_CLEAN_ROWS,
    RAW_DROPPED_COLUMNS,
    RAW_REQUIRED_COLUMNS,
    SOURCE_CITY,
)

log = logging.getLogger("ingestion")

RAW_SNAPSHOT_NAME = "zomato_raw.parquet"


class SchemaError(RuntimeError):
    """The raw data is missing columns the pipeline needs."""


class BuildError(RuntimeError):
    """The build produced output that fails a sanity check."""


# --------------------------------------------------------------------------- loading


def _atomic_write(path: Path, write) -> None:
    """Write via a temp file in the same folder, then rename, so a crash never leaves a
    half-written file in place of a good one (P1-08)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        write(Path(tmp))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def download_raw(raw_dir: Path) -> pd.DataFrame:
    """Download the dataset from Hugging Face and return it as a DataFrame."""
    from datasets import load_dataset  # imported lazily: slow import, not needed for tests

    log.info("Downloading %s from Hugging Face…", DATASET_NAME)
    ds = load_dataset(DATASET_NAME, split=DATASET_SPLIT, cache_dir=str(raw_dir / "hf_cache"))
    return ds.to_pandas()


def load_raw(settings: Settings, refresh: bool = False) -> pd.DataFrame:
    """Return the raw data, preferring the local snapshot unless refresh=True.

    If a download fails but a snapshot exists, the snapshot is used (P1-01, P1-05).
    """
    snapshot = settings.raw_data_dir / RAW_SNAPSHOT_NAME
    if snapshot.exists() and not refresh:
        log.info("Using cached raw snapshot %s", snapshot)
        return pd.read_parquet(snapshot)

    try:
        raw = download_raw(settings.raw_data_dir)
    except Exception as exc:  # network errors, dataset removed or renamed, auth…
        if snapshot.exists():
            log.warning("Download failed (%s); falling back to cached snapshot.", exc)
            return pd.read_parquet(snapshot)
        raise RuntimeError(
            f"Could not download {DATASET_NAME} and no cached copy exists at {snapshot}. "
            f"Check your internet connection or that the dataset still exists. ({exc})"
        ) from exc

    check_schema(raw)
    keep = [col for col in raw.columns if col not in RAW_DROPPED_COLUMNS]
    _atomic_write(snapshot, lambda p: raw[keep].to_parquet(p, index=False))
    log.info("Saved raw snapshot (%d rows) to %s", len(raw), snapshot)
    return raw[keep]


def check_schema(raw: pd.DataFrame) -> None:
    """Fail loudly if required columns are missing (P1-03). Extra columns are ignored (P1-04)."""
    missing = [col for col in RAW_REQUIRED_COLUMNS if col not in raw.columns]
    if missing:
        raise SchemaError(f"Raw dataset is missing required columns: {missing}")


# --------------------------------------------------------------------------- cleaning


def _raw_value_present(value: Any) -> bool:
    return not c.is_missing(value) and str(value).strip() not in {"", "-"}


def clean_dataframe(
    raw: pd.DataFrame, low_max: int, medium_max: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Turn raw rows into the clean schema. Returns (clean DataFrame, build report)."""
    check_schema(raw)
    report: Counter = Counter(raw_rows=len(raw))
    rows: list[dict[str, Any]] = []

    for rec in raw[RAW_REQUIRED_COLUMNS].to_dict("records"):
        raw_name = rec["name"]
        name = c.clean_text(raw_name)
        if name is None:
            report["dropped_missing_name"] += 1  # P1-49
            continue
        if isinstance(raw_name, str) and c.fix_encoding(raw_name) != raw_name:
            report["encoding_repaired_names"] += 1

        area = c.clean_text(rec["listed_in(city)"])
        location = c.clean_text(rec["location"])
        if location is None:
            if area is None:
                report["dropped_missing_location"] += 1  # P1-51
                continue
            location = area  # P1-50
            report["location_filled_from_area"] += 1

        rating, is_new = c.parse_rating(rec["rate"])
        if rating is None and not is_new and _raw_value_present(rec["rate"]):
            report["invalid_rating"] += 1  # P1-15, P1-18

        cost = c.parse_cost(rec["approx_cost(for two people)"])
        if cost is None and _raw_value_present(rec["approx_cost(for two people)"]):
            report["invalid_cost"] += 1  # P1-24

        address = c.clean_text(rec["address"]) or ""
        rows.append(
            {
                "_key": f"{c.norm_key(name)}|{c.norm_key(address)}",
                "name": name,
                "location": location,
                "area": area,
                "address": address,
                "cuisines": c.split_list(rec["cuisines"]),
                "cost_for_two": cost,
                "rating": rating,
                "is_new": is_new,
                "votes": c.parse_votes(rec["votes"]),
                "rest_type": c.clean_text(rec["rest_type"]),
                "online_order": c.parse_yes_no(rec["online_order"]),
                "book_table": c.parse_yes_no(rec["book_table"]),
                "category": c.clean_text(rec["listed_in(type)"]),
                "dish_liked": c.truncate_words(rec["dish_liked"], DISH_LIKED_MAX_CHARS),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise BuildError("No rows survived cleaning.")

    df = _deduplicate(df, report)

    df["id"] = [c.make_id(n, a) for n, a in zip(df["name"], df["address"])]
    if df["id"].duplicated().any():  # P1-65
        dupes = df.loc[df["id"].duplicated(keep=False), ["id", "name", "address"]]
        raise BuildError(f"Duplicate ids after build:\n{dupes.head(10)}")

    df["location_norm"] = df["location"].str.lower()
    df["cuisines_norm"] = df["cuisines"].map(lambda xs: [x.lower() for x in xs])
    df["budget_band"] = [c.budget_band(v, low_max, medium_max) for v in df["cost_for_two"]]
    df["cost_for_two"] = df["cost_for_two"].astype("Int64")
    df["rating"] = df["rating"].astype("float64")
    df["votes"] = df["votes"].astype("int64")

    df = df.sort_values(["location", "name", "id"], kind="stable").reset_index(drop=True)
    df = df[CLEAN_COLUMNS]

    report["clean_rows"] = len(df)
    report["unrated_rows"] = int(df["rating"].isna().sum())
    report["new_rows"] = int(df["is_new"].sum())
    report["missing_cost_rows"] = int(df["cost_for_two"].isna().sum())
    report["no_cuisine_rows"] = int((df["cuisines"].str.len() == 0).sum())

    if len(df) < MIN_CLEAN_ROWS:  # P1-67
        raise BuildError(
            f"Only {len(df)} rows survived cleaning (minimum {MIN_CLEAN_ROWS}). "
            "The raw data or cleaning rules have probably changed."
        )
    return df, dict(report)


def _deduplicate(df: pd.DataFrame, report: Counter) -> pd.DataFrame:
    """One row per (normalized name, normalized address).

    The raw data repeats a restaurant once per Zomato listing category and listing area
    (P1-60). We keep the row with the most votes, since it is the most recent snapshot
    (P1-61), and merge the categories and areas of all copies.
    """
    before = len(df)
    conflicts = df.groupby("_key", sort=False)[["rating", "votes", "cost_for_two"]].nunique(
        dropna=False
    )
    report["duplicate_groups_with_conflicts"] = int((conflicts > 1).any(axis=1).sum())

    merged = df.groupby("_key", sort=False).agg(
        categories=("category", lambda s: sorted({x for x in s if x})),
        areas=("area", lambda s: sorted({x for x in s if x})),
    )

    ordered = df.assign(_rating_sort=df["rating"].fillna(-1)).sort_values(
        ["votes", "_rating_sort"], ascending=False, kind="stable"
    )
    best = ordered.drop_duplicates("_key", keep="first").drop(columns=["_rating_sort"])
    best = best.drop(columns=["category", "area"]).join(merged, on="_key")

    report["duplicate_rows_merged"] = before - len(best)
    return best.drop(columns=["_key"])


# --------------------------------------------------------------------------- outputs


def build_metadata(df: pd.DataFrame, report: dict[str, Any], settings: Settings) -> dict[str, Any]:
    location_counts = df["location"].value_counts()
    cuisine_counts = Counter(x for xs in df["cuisines"] for x in xs)
    return {
        "source_dataset": DATASET_NAME,
        "city": SOURCE_CITY,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "row_count": int(len(df)),
        "locations": sorted(location_counts.index.tolist(), key=str.lower),
        "location_counts": {k: int(v) for k, v in sorted(location_counts.items())},
        "cuisines": sorted(cuisine_counts, key=str.lower),
        "cuisine_counts": dict(sorted(cuisine_counts.items())),
        "categories": sorted({x for xs in df["categories"] for x in xs}),
        "budget_bands": {
            "low": [0, settings.budget_low_max],
            "medium": [settings.budget_low_max + 1, settings.budget_medium_max],
            "high": [settings.budget_medium_max + 1, None],
        },
        "budget_band_counts": {
            k: int(v) for k, v in df["budget_band"].value_counts(dropna=False).items() if k
        },
        "build_report": report,
    }


def write_outputs(df: pd.DataFrame, metadata: dict[str, Any], settings: Settings) -> None:
    _atomic_write(settings.data_path, lambda p: df.to_parquet(p, index=False))
    _atomic_write(
        settings.metadata_path,
        lambda p: p.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"),
    )


def build(settings: Settings, refresh: bool = False) -> dict[str, Any]:
    raw = load_raw(settings, refresh=refresh)
    df, report = clean_dataframe(raw, settings.budget_low_max, settings.budget_medium_max)
    metadata = build_metadata(df, report, settings)
    write_outputs(df, metadata, settings)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the clean restaurant dataset.")
    parser.add_argument("--refresh", action="store_true", help="re-download the raw dataset")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("httpx", "huggingface_hub", "datasets", "fsspec"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = get_settings()
    try:
        metadata = build(settings, refresh=args.refresh)
    except (SchemaError, BuildError, RuntimeError) as exc:
        log.error("Build failed: %s", exc)
        return 1

    r = metadata["build_report"]
    log.info(
        "Done: %d raw rows -> %d restaurants in %d locations, %d cuisines.",
        r["raw_rows"], metadata["row_count"], len(metadata["locations"]), len(metadata["cuisines"]),
    )
    log.info("Report: %s", json.dumps(r))
    log.info("Wrote %s and %s", settings.data_path, settings.metadata_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
