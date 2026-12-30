"""Stage 1: Download NYC TLC Yellow Taxi & Open-Meteo weather data, clean month-by-month,
and save cleaning audit log + memory-safe hourly zone aggregates.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

REQUIRED_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "trip_distance",
    "fare_amount",
    "total_amount",
]


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a file with streaming if it does not already exist locally."""
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Using cached file: %s (%.2f MB)", dest.name, dest.stat().st_size / 1e6)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest.name)

    for attempt in range(1, 4):
        try:
            with requests.get(url, stream=True, timeout=(15, 30)) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
            tmp_path.replace(dest)
            logger.info("Downloaded %s (%.2f MB)", dest.name, dest.stat().st_size / 1e6)
            return dest
        except Exception as exc:
            logger.warning("Attempt %d failed for %s: %s", attempt, url, exc)
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt == 3:
                raise
            time.sleep(2 * attempt)
    return dest


def fetch_open_meteo_weather(year: int, dest: Path) -> Path:
    """Fetch hourly Central Park historical weather from Open-Meteo Archive API."""
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Using cached weather CSV: %s", dest.name)
        return dest

    params = {
        "latitude": 40.7812,
        "longitude": -73.9665,
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": "temperature_2m,precipitation,snowfall,wind_speed_10m,weather_code",
        "timezone": "America/New_York",
    }
    logger.info("Fetching Open-Meteo hourly weather for %d (Central Park NYC)...", year)
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()

    hourly = payload["hourly"]
    weather_df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(hourly["time"]),
            "temperature_2m": hourly["temperature_2m"],
            "precipitation": hourly["precipitation"],
            "snowfall": hourly["snowfall"],
            "wind_speed_10m": hourly["wind_speed_10m"],
            "weather_code": hourly["weather_code"],
        }
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    weather_df.to_csv(dest, index=False)
    logger.info("Saved weather CSV: %s (%d hourly rows)", dest.name, len(weather_df))
    return dest


def clean_month_parquet(
    parquet_path: Path,
    year: int,
    valid_zone_ids: set[int],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read one monthly Parquet file with bounded memory, apply cleaning rules,
    and return hourly zone-level aggregates plus sequential audit counts.
    """
    pf = pq.ParquetFile(parquet_path)
    available_cols = set(pf.schema_arrow.names)
    missing = [c for c in REQUIRED_COLUMNS if c not in available_cols]
    if missing:
        raise ValueError(f"{parquet_path.name} missing required columns: {missing}")

    year_start = pd.Timestamp(f"{year}-01-01 00:00:00")
    year_end = pd.Timestamp(f"{year + 1}-01-01 00:00:00")

    audit = {
        "raw_rows": 0,
        "dropped_out_of_year": 0,
        "dropped_non_positive_duration_order": 0,
        "dropped_duration_bounds": 0,
        "dropped_distance_bounds": 0,
        "dropped_fare_bounds": 0,
        "dropped_invalid_location": 0,
        "clean_rows": 0,
    }

    monthly_chunks: list[pd.DataFrame] = []

    # Process in row groups / batches so peak RAM stays minimal
    for batch in pf.iter_batches(batch_size=500_000, columns=REQUIRED_COLUMNS):
        df = batch.to_pandas()
        audit["raw_rows"] += len(df)

        # Ensure naive datetime64[ns]
        df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
        df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")

        # Rule 1: Keep timestamps strictly within chosen calendar year
        mask_year = (
            df["tpep_pickup_datetime"].notna()
            & df["tpep_dropoff_datetime"].notna()
            & (df["tpep_pickup_datetime"] >= year_start)
            & (df["tpep_pickup_datetime"] < year_end)
            & (df["tpep_dropoff_datetime"] >= year_start)
            & (df["tpep_dropoff_datetime"] < year_end)
        )
        audit["dropped_out_of_year"] += int((~mask_year).sum())
        df = df.loc[mask_year]
        if df.empty:
            continue

        # Rule 2: tpep_dropoff_datetime > tpep_pickup_datetime
        dur_sec = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds()
        mask_order = dur_sec > 0
        audit["dropped_non_positive_duration_order"] += int((~mask_order).sum())
        df = df.loc[mask_order]
        dur_sec = dur_sec.loc[mask_order]
        if df.empty:
            continue

        # Rule 3: Trip duration in [1 minute, 6 hours] -> [60, 21600] seconds
        mask_dur = (dur_sec >= 60.0) & (dur_sec <= 21600.0)
        audit["dropped_duration_bounds"] += int((~mask_dur).sum())
        df = df.loc[mask_dur]
        dur_sec = dur_sec.loc[mask_dur]
        if df.empty:
            continue

        # Rule 4: trip_distance in (0, 100] miles
        mask_dist = df["trip_distance"].notna() & (df["trip_distance"] > 0.0) & (df["trip_distance"] <= 100.0)
        audit["dropped_distance_bounds"] += int((~mask_dist).sum())
        df = df.loc[mask_dist]
        dur_sec = dur_sec.loc[mask_dist]
        if df.empty:
            continue

        # Rule 5: fare_amount in (0, 500] USD
        mask_fare = df["fare_amount"].notna() & (df["fare_amount"] > 0.0) & (df["fare_amount"] <= 500.0)
        audit["dropped_fare_bounds"] += int((~mask_fare).sum())
        df = df.loc[mask_fare]
        dur_sec = dur_sec.loc[mask_fare]
        if df.empty:
            continue

        # Rule 6: Valid PULocationID present in taxi_zone_lookup.csv
        loc_numeric = pd.to_numeric(df["PULocationID"], errors="coerce")
        mask_loc = loc_numeric.notna() & loc_numeric.isin(valid_zone_ids)
        audit["dropped_invalid_location"] += int((~mask_loc).sum())
        df = df.loc[mask_loc].copy()
        dur_sec = dur_sec.loc[mask_loc]
        if df.empty:
            continue

        audit["clean_rows"] += len(df)
        df["PULocationID"] = loc_numeric.loc[mask_loc].astype(np.int32)
        df["pickup_hour"] = df["tpep_pickup_datetime"].dt.floor("h")
        df["duration_min"] = dur_sec / 60.0
        df["total_amount"] = pd.to_numeric(df["total_amount"], errors="coerce").fillna(0.0)

        agg = (
            df.groupby(["pickup_hour", "PULocationID"], as_index=False)
            .agg(
                trip_count=("PULocationID", "size"),
                sum_distance=("trip_distance", "sum"),
                sum_fare=("fare_amount", "sum"),
                sum_total=("total_amount", "sum"),
                sum_duration_min=("duration_min", "sum"),
            )
        )
        monthly_chunks.append(agg)

    if not monthly_chunks:
        return pd.DataFrame(), audit

    month_agg = (
        pd.concat(monthly_chunks, ignore_index=True)
        .groupby(["pickup_hour", "PULocationID"], as_index=False)
        .sum()
    )
    return month_agg, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Download and clean NYC TLC Yellow Taxi data.")
    parser.add_argument("--year", type=int, default=2024, help="Calendar year to process (default: 2024)")
    args = parser.parse_args()
    year = args.year

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Zone lookup
    zone_lookup_path = download_file(ZONE_LOOKUP_URL, RAW_DIR / "taxi_zone_lookup.csv")
    zones_df = pd.read_csv(zone_lookup_path)
    # Exclude Unknown/NV zones (LocationID 264, 265) or missing Borough/Zone
    zones_valid = zones_df.dropna(subset=["LocationID", "Borough", "Zone"]).copy()
    zones_valid["LocationID"] = zones_valid["LocationID"].astype(int)
    zones_valid = zones_valid[~zones_valid["Borough"].isin(["Unknown", "N/A"])]
    valid_zone_ids = set(zones_valid["LocationID"].tolist())
    logger.info("Loaded taxi_zone_lookup.csv: %d total rows, %d valid NYC/EWR zones", len(zones_df), len(valid_zone_ids))

    # 2. Weather data
    weather_path = fetch_open_meteo_weather(year, RAW_DIR / f"nyc_weather_{year}.csv")
    # Save a copy at standard path as well
    pd.read_csv(weather_path).to_csv(RAW_DIR / "nyc_weather.csv", index=False)

    # 3. Monthly yellow taxi files
    all_aggs: list[pd.DataFrame] = []
    audit_rows: list[dict] = []

    for month in range(1, 13):
        fname = f"yellow_tripdata_{year}-{month:02d}.parquet"
        url = f"{TLC_BASE_URL}/{fname}"
        local_path = download_file(url, RAW_DIR / fname)

        logger.info("Cleaning %s ...", fname)
        month_agg, audit = clean_month_parquet(local_path, year, valid_zone_ids)
        audit["month"] = f"{year}-{month:02d}"
        audit["retention_pct"] = round(100.0 * audit["clean_rows"] / max(audit["raw_rows"], 1), 2)
        audit_rows.append(audit)
        if not month_agg.empty:
            all_aggs.append(month_agg)
        logger.info(
            "  %s: raw=%s -> clean=%s (%.2f%% kept)",
            audit["month"],
            f"{audit['raw_rows']:,}",
            f"{audit['clean_rows']:,}",
            audit["retention_pct"],
        )

    # Combine all months
    full_agg = (
        pd.concat(all_aggs, ignore_index=True)
        .groupby(["pickup_hour", "PULocationID"], as_index=False)
        .sum()
        .sort_values(["pickup_hour", "PULocationID"])
        .reset_index(drop=True)
    )
    full_agg = full_agg.merge(
        zones_valid[["LocationID", "Borough", "Zone", "service_zone"]],
        left_on="PULocationID",
        right_on="LocationID",
        how="left",
    ).drop(columns=["LocationID"])

    agg_out = PROCESSED_DIR / "hourly_zone_trips.parquet"
    full_agg.to_parquet(agg_out, index=False)
    logger.info("Saved hourly zone aggregates to %s (%s rows)", agg_out, f"{len(full_agg):,}")

    # Save audit table
    audit_df = pd.DataFrame(audit_rows)
    total_row = {
        "month": "TOTAL",
        "raw_rows": int(audit_df["raw_rows"].sum()),
        "dropped_out_of_year": int(audit_df["dropped_out_of_year"].sum()),
        "dropped_non_positive_duration_order": int(audit_df["dropped_non_positive_duration_order"].sum()),
        "dropped_duration_bounds": int(audit_df["dropped_duration_bounds"].sum()),
        "dropped_distance_bounds": int(audit_df["dropped_distance_bounds"].sum()),
        "dropped_fare_bounds": int(audit_df["dropped_fare_bounds"].sum()),
        "dropped_invalid_location": int(audit_df["dropped_invalid_location"].sum()),
        "clean_rows": int(audit_df["clean_rows"].sum()),
    }
    total_row["retention_pct"] = round(100.0 * total_row["clean_rows"] / max(total_row["raw_rows"], 1), 2)
    audit_df = pd.concat([audit_df, pd.DataFrame([total_row])], ignore_index=True)

    audit_csv = PROCESSED_DIR / "cleaning_audit.csv"
    audit_df.to_csv(audit_csv, index=False)

    metadata = {
        "year": year,
        "raw_rows": total_row["raw_rows"],
        "clean_rows": total_row["clean_rows"],
        "retention_pct": total_row["retention_pct"],
        "unique_pickup_zones": int(full_agg["PULocationID"].nunique()),
        "hourly_zone_rows": int(len(full_agg)),
    }
    with open(PROCESSED_DIR / "dataset_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        "Stage 1 complete! Total raw=%s, clean=%s (%.2f%% kept)",
        f"{total_row['raw_rows']:,}",
        f"{total_row['clean_rows']:,}",
        total_row["retention_pct"],
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Stage 1 failed")
        sys.exit(1)
