"""Stage 3 & 4: Build continuous hourly time series (Citywide + Top 5 zones)
and engineer strictly leakage-free lag, rolling, calendar, holiday, and weather features.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

import holidays
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def load_continuous_weather(year: int, full_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Load Open-Meteo hourly weather and align cleanly onto the continuous hourly index."""
    weather_path = RAW_DIR / f"nyc_weather_{year}.csv"
    if not weather_path.exists():
        weather_path = RAW_DIR / "nyc_weather.csv"
    w = pd.read_csv(weather_path)
    w["datetime"] = pd.to_datetime(w["datetime"])

    # Handle DST fallback duplicate hour (1:00 AM) or spring-forward gap cleanly
    w = w.groupby("datetime", as_index=False).mean(numeric_only=True)
    w = w.set_index("datetime").reindex(full_index)
    w = w.ffill().bfill()
    w = w.rename_axis("pickup_hour").reset_index()
    w["is_heavy_rain_or_snow"] = ((w["precipitation"] >= 2.5) | (w["snowfall"] > 0.0)).astype(int)
    return w


def engineer_series_features(
    series_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    us_ny_holidays: holidays.HolidayBase,
) -> pd.DataFrame:
    """Create lag, shifted-rolling, calendar, holiday, and weather features for one series."""
    df = series_df.sort_values("pickup_hour").reset_index(drop=True).copy()
    y = df["y"].astype(float)

    # Strict lags (past observations only)
    df["lag_1"] = y.shift(1)
    df["lag_24"] = y.shift(24)
    df["lag_168"] = y.shift(168)

    # Strictly shifted by 1 hour BEFORE rolling so target y_t never enters its own window (1h-ahead)
    y_shifted = y.shift(1)
    df["rolling_mean_3h"] = y_shifted.rolling(window=3, min_periods=3).mean()
    df["rolling_mean_24h"] = y_shifted.rolling(window=24, min_periods=24).mean()
    df["rolling_mean_168h"] = y_shifted.rolling(window=168, min_periods=168).mean()
    df["rolling_std_24h"] = y_shifted.rolling(window=24, min_periods=24).std()

    # Strictly shifted by 24 hours BEFORE rolling for fair >=24h-ahead day-ahead forecasting
    y_shifted_24 = y.shift(24)
    df["rolling_mean_24h_s24"] = y_shifted_24.rolling(window=24, min_periods=24).mean()
    df["rolling_mean_168h_s24"] = y_shifted_24.rolling(window=168, min_periods=168).mean()
    df["rolling_std_24h_s24"] = y_shifted_24.rolling(window=24, min_periods=24).std()

    # Calendar features
    dt = df["pickup_hour"]
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["day_of_month"] = dt.dt.day
    df["month"] = dt.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Cyclical encodings
    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)

    # US / NY Holiday indicators
    dates = dt.dt.date
    df["holiday_name"] = dates.map(lambda d: us_ny_holidays.get(d, ""))
    df["is_holiday"] = (df["holiday_name"] != "").astype(int)
    df["is_holiday_eve"] = (dt + pd.Timedelta(days=1)).dt.date.isin(us_ny_holidays).astype(int)
    df["is_holiday_after"] = (dt - pd.Timedelta(days=1)).dt.date.isin(us_ny_holidays).astype(int)

    # Merge hourly weather
    df = df.merge(weather_df, on="pickup_hour", how="left")
    return df


def main() -> None:
    agg_path = PROCESSED_DIR / "hourly_zone_trips.parquet"
    meta_path = PROCESSED_DIR / "dataset_metadata.json"
    if not agg_path.exists():
        raise FileNotFoundError(f"Missing {agg_path}; run src/01_download_clean.py first.")

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    year = int(meta["year"])

    agg = pd.read_parquet(agg_path)
    agg["pickup_hour"] = pd.to_datetime(agg["pickup_hour"])

    full_index = pd.date_range(f"{year}-01-01 00:00:00", f"{year}-12-31 23:00:00", freq="h")
    logger.info("Continuous hourly grid: %d hours (%s to %s)", len(full_index), full_index[0], full_index[-1])

    # Identify Top 5 busiest zones across the full year
    top5 = (
        agg.groupby(["PULocationID", "Zone", "Borough"], as_index=False)["trip_count"]
        .sum()
        .sort_values("trip_count", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )
    top5_records = top5.to_dict(orient="records")
    with open(PROCESSED_DIR / "top5_zones_metadata.json", "w", encoding="utf-8") as f:
        json.dump(top5_records, f, indent=2)
    logger.info("Top 5 pickup zones: %s", [(r["PULocationID"], r["Zone"]) for r in top5_records])

    # Stage 3: Continuous hourly series for Citywide & Top 5 zones
    city_hourly = (
        agg.groupby("pickup_hour", as_index=False)["trip_count"]
        .sum()
        .set_index("pickup_hour")
        .reindex(full_index, fill_value=0)
        .rename_axis("pickup_hour")
        .reset_index()
        .rename(columns={"trip_count": "y"})
    )
    city_hourly["series_id"] = "citywide"
    city_hourly["LocationID"] = 0
    city_hourly["series_name"] = "Citywide (All NYC Zones)"
    city_hourly["borough"] = "All"

    series_frames = [city_hourly]
    for row in top5_records:
        loc_id = int(row["PULocationID"])
        z_df = (
            agg[agg["PULocationID"] == loc_id]
            .set_index("pickup_hour")[["trip_count"]]
            .reindex(full_index, fill_value=0)
            .rename_axis("pickup_hour")
            .reset_index()
            .rename(columns={"trip_count": "y"})
        )
        z_df["series_id"] = f"zone_{loc_id}"
        z_df["LocationID"] = loc_id
        z_df["series_name"] = f"{row['Zone']} ({row['Borough']})"
        z_df["borough"] = row["Borough"]
        series_frames.append(z_df)

    hourly_all = pd.concat(series_frames, ignore_index=True)
    hourly_all.to_parquet(PROCESSED_DIR / "hourly_all_series.parquet", index=False)
    city_hourly.to_parquet(PROCESSED_DIR / "hourly_citywide.parquet", index=False)
    hourly_all[hourly_all["series_id"] != "citywide"].to_parquet(PROCESSED_DIR / "hourly_top5_zones.parquet", index=False)
    logger.info("Saved Stage 3 continuous hourly datasets (%d rows total)", len(hourly_all))

    # Stage 4: Weather + Leakage-Free Feature Engineering
    weather_df = load_continuous_weather(year, full_index)
    us_ny_holidays = holidays.country_holidays("US", subdiv="NY", years=[year - 1, year, year + 1])

    feat_frames = []
    for sid, grp in hourly_all.groupby("series_id", sort=False):
        feat_grp = engineer_series_features(grp, weather_df, us_ny_holidays)
        feat_frames.append(feat_grp)

    features_df = pd.concat(feat_frames, ignore_index=True)

    # Drop initial warm-up rows with NaN lags/rolling stats cleanly before modeling
    lag_cols = [
        "lag_1",
        "lag_24",
        "lag_168",
        "rolling_mean_3h",
        "rolling_mean_24h",
        "rolling_mean_168h",
        "rolling_std_24h",
        "rolling_mean_24h_s24",
        "rolling_mean_168h_s24",
        "rolling_std_24h_s24",
    ]
    before_drop = len(features_df)
    features_clean = features_df.dropna(subset=lag_cols).reset_index(drop=True)
    dropped = before_drop - len(features_clean)

    # Assert zero NaNs in numeric feature columns
    numeric_check_cols = lag_cols + [
        "hour",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "is_holiday",
        "is_holiday_eve",
        "is_holiday_after",
        "temperature_2m",
        "precipitation",
        "snowfall",
        "wind_speed_10m",
        "weather_code",
        "is_heavy_rain_or_snow",
    ]
    null_counts = features_clean[numeric_check_cols].isna().sum()
    if int(null_counts.sum()) > 0:
        raise ValueError(f"Unexpected NaNs in engineered features: {null_counts[null_counts > 0].to_dict()}")

    out_path = PROCESSED_DIR / "features_all_series.parquet"
    features_clean.to_parquet(out_path, index=False)
    logger.info(
        "Stage 3 & 4 complete: dropped %d warm-up rows -> saved %d feature rows to %s",
        dropped,
        len(features_clean),
        out_path,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Stage 3 & 4 failed")
        sys.exit(1)
