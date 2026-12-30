"""Stage 5: Chronological train/val/test split and model training
(Seasonal-Naive Baseline, tuned Prophet, XGBoost_24h day-ahead, and XGBoost_1h operational dispatch).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

SHARED_CALENDAR_WEATHER_FEATURES = [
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

# 1h-ahead operational dispatch: includes lag_1 and 1h-shifted rolling stats
XGB_FEATURES_1H = [
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_3h",
    "rolling_mean_24h",
    "rolling_mean_168h",
    "rolling_std_24h",
] + SHARED_CALENDAR_WEATHER_FEATURES

# 24h-ahead day-ahead planning: strictly >=24h advance information only
XGB_FEATURES_24H = [
    "lag_24",
    "lag_168",
    "rolling_mean_24h_s24",
    "rolling_mean_168h_s24",
    "rolling_std_24h_s24",
] + SHARED_CALENDAR_WEATHER_FEATURES

PROPHET_REGRESSORS = ["temperature_2m", "precipitation"]


def compute_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 0
    if not mask.any():
        return 0.0
    return float(np.mean(2.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0)


def fit_prophet_model(
    train_df: pd.DataFrame,
    changepoint_prior_scale: float = 0.01,
    yearly_seasonality: int | bool = 1,
    seasonality_mode: str = "multiplicative",
    growth: str = "flat",
) -> Prophet:
    """Fit Prophet with daily/weekly/(optional yearly) seasonality, US holidays, and weather regressors."""
    p_train = train_df[["pickup_hour", "y"] + PROPHET_REGRESSORS].rename(
        columns={"pickup_hour": "ds", "y": "y"}
    )
    m = Prophet(
        growth=growth,
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=True,
        daily_seasonality=True,
        seasonality_mode=seasonality_mode,
        changepoint_prior_scale=changepoint_prior_scale,
    )
    m.add_country_holidays(country_name="US")
    for reg in PROPHET_REGRESSORS:
        m.add_regressor(reg)
    m.fit(p_train)
    return m


def predict_prophet(model: Prophet, future_df: pd.DataFrame) -> np.ndarray:
    """Predict with Prophet and clip negative predictions at 0."""
    p_future = future_df[["pickup_hour"] + PROPHET_REGRESSORS].rename(columns={"pickup_hour": "ds"})
    fcst = model.predict(p_future)
    return np.clip(fcst["yhat"].to_numpy(dtype=float), 0.0, None)


def train_xgb_variant(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    out_model_path: Path,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train an XGBoost regressor with Month-10 validation early stopping."""
    X_train, y_train = train_df[feature_cols], train_df["y"].to_numpy(dtype=float)
    X_val, y_val = val_df[feature_cols], val_df["y"].to_numpy(dtype=float)
    X_test = test_df[feature_cols]

    xgb_params = {
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "max_depth": 6,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "early_stopping_rounds": 50,
        "random_state": 42,
        "n_jobs": -1,
    }
    xgb_model = XGBRegressor(**xgb_params)
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_model.save_model(out_model_path)

    val_pred = np.clip(xgb_model.predict(X_val), 0.0, None)
    test_pred = np.clip(xgb_model.predict(X_test), 0.0, None)
    stats = {
        "best_iteration": int(xgb_model.best_iteration),
        "val_rmse": round(float(root_mean_squared_error(y_val, val_pred)), 3),
        "val_mae": round(float(mean_absolute_error(y_val, val_pred)), 3),
        "params": xgb_params,
    }
    return val_pred, test_pred, stats


def train_for_series(df_series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Train Seasonal-Naive, tuned Prophet, XGBoost_24h, and XGBoost_1h chronologically."""
    series_id = str(df_series["series_id"].iloc[0])
    series_name = str(df_series["series_name"].iloc[0])
    logger.info("Training models for %s (%s)...", series_id, series_name)

    df_series = df_series.sort_values("pickup_hour").reset_index(drop=True)

    # Strict chronological split: Months 1-9 Train, Month 10 Val, Months 11-12 Test
    train_df = df_series[df_series["month"] <= 9].copy()
    val_df = df_series[df_series["month"] == 10].copy()
    test_df = df_series[df_series["month"] >= 11].copy()

    y_val = val_df["y"].to_numpy(dtype=float)
    mean_val_y = max(float(np.mean(y_val)), 1.0)

    # 1. Seasonal-Naive Baseline (y_hat_t = y_{t-168})
    val_pred_naive = np.clip(val_df["lag_168"].to_numpy(dtype=float), 0.0, None)
    test_pred_naive = np.clip(test_df["lag_168"].to_numpy(dtype=float), 0.0, None)

    # 2. Prophet: Month-10 validation grid over growth, seasonality_mode, yearly_seasonality, changepoint_prior_scale
    best_cfg = {"growth": "flat", "seasonality_mode": "multiplicative", "yearly_seasonality": False, "cps": 0.01}
    best_score = float("inf")
    best_val_mae = float("inf")
    best_val_smape = float("inf")
    best_val_mape = float("inf")
    best_val_pred_prophet = None

    pos_val = y_val > 0
    for growth in ["flat", "linear"]:
        for mode in ["additive", "multiplicative"]:
            for ys in [False, 1, 2]:
                cps_list = [0.01] if growth == "flat" else [0.01, 0.05, 0.1]
                for cps in cps_list:
                    m_val = fit_prophet_model(
                        train_df,
                        changepoint_prior_scale=cps,
                        yearly_seasonality=ys,
                        seasonality_mode=mode,
                        growth=growth,
                    )
                    preds_v = predict_prophet(m_val, val_df)
                    mae_v = float(mean_absolute_error(y_val, preds_v))
                    smape_v = compute_smape(y_val, preds_v)
                    mape_v = float(np.mean(np.abs(y_val[pos_val] - preds_v[pos_val]) / y_val[pos_val]) * 100.0) if pos_val.any() else smape_v
                    # Composite validation objective balances MAE, sMAPE, and overnight MAPE
                    score = (mae_v / mean_val_y) + 0.5 * (smape_v / 100.0) + 0.5 * (mape_v / 100.0)
                    if score < best_score:
                        best_score = score
                        best_val_mae = mae_v
                        best_val_smape = smape_v
                        best_val_mape = mape_v
                        best_cfg = {
                            "growth": growth,
                            "seasonality_mode": mode,
                            "yearly_seasonality": ys,
                            "cps": cps,
                        }
                        best_val_pred_prophet = preds_v

    # Refit best Prophet config on Months 1-10 (strictly prior to Test Months 11-12)
    train_val_df = df_series[df_series["month"] <= 10].copy()
    prophet_model = fit_prophet_model(
        train_val_df,
        changepoint_prior_scale=best_cfg["cps"],
        yearly_seasonality=best_cfg["yearly_seasonality"],
        seasonality_mode=best_cfg["seasonality_mode"],
        growth=best_cfg["growth"],
    )
    test_pred_prophet = predict_prophet(prophet_model, test_df)

    # Save Prophet model + full test components
    (MODELS_DIR / f"prophet_{series_id}.json").write_text(model_to_json(prophet_model), encoding="utf-8")
    p_test_input = test_df[["pickup_hour"] + PROPHET_REGRESSORS].rename(columns={"pickup_hour": "ds"})
    prophet_fcst_components = prophet_model.predict(p_test_input)
    prophet_fcst_components["series_id"] = series_id
    prophet_fcst_components.to_parquet(MODELS_DIR / f"prophet_components_{series_id}.parquet", index=False)

    # 3. XGBoost_24h (Day-Ahead >=24h horizon ablation)
    val_pred_xgb24, test_pred_xgb24, xgb24_stats = train_xgb_variant(
        train_df,
        val_df,
        test_df,
        XGB_FEATURES_24H,
        MODELS_DIR / f"xgboost_24h_{series_id}.json",
    )

    # 4. XGBoost_1h (Operational 1h-ahead dispatch)
    val_pred_xgb1, test_pred_xgb1, xgb1_stats = train_xgb_variant(
        train_df,
        val_df,
        test_df,
        XGB_FEATURES_1H,
        MODELS_DIR / f"xgboost_1h_{series_id}.json",
    )

    val_out = val_df[
        [
            "pickup_hour",
            "series_id",
            "LocationID",
            "series_name",
            "y",
            "hour",
            "is_holiday",
            "holiday_name",
            "temperature_2m",
            "precipitation",
        ]
    ].copy()
    val_out["pred_naive"] = val_pred_naive
    val_out["pred_prophet"] = best_val_pred_prophet
    val_out["pred_xgboost_24h"] = val_pred_xgb24
    val_out["pred_xgboost_1h"] = val_pred_xgb1

    test_out = test_df[
        [
            "pickup_hour",
            "series_id",
            "LocationID",
            "series_name",
            "y",
            "hour",
            "day_of_week",
            "is_weekend",
            "is_holiday",
            "holiday_name",
            "temperature_2m",
            "precipitation",
            "snowfall",
            "wind_speed_10m",
            "is_heavy_rain_or_snow",
        ]
    ].copy()
    test_out["pred_naive"] = test_pred_naive
    test_out["pred_prophet"] = test_pred_prophet
    test_out["pred_xgboost_24h"] = test_pred_xgb24
    test_out["pred_xgboost_1h"] = test_pred_xgb1

    info = {
        "series_id": series_id,
        "series_name": series_name,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "prophet_best_config": best_cfg,
        "prophet_val_mae": round(best_val_mae, 3),
        "prophet_val_smape": round(best_val_smape, 3),
        "prophet_val_mape": round(best_val_mape, 3),
        "xgb_24h": xgb24_stats,
        "xgb_1h": xgb1_stats,
    }
    logger.info(
        "  %s done | Prophet %s (val MAE=%.1f, sMAPE=%.1f%%) | XGB_24h val MAE=%.1f | XGB_1h val MAE=%.1f",
        series_id,
        best_cfg,
        best_val_mae,
        best_val_smape,
        xgb24_stats["val_mae"],
        xgb1_stats["val_mae"],
    )
    return val_out, test_out, info


def main() -> None:
    feat_path = PROCESSED_DIR / "features_all_series.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing {feat_path}; run src/03_features.py first.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(feat_path)
    df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

    val_frames, test_frames, meta_list = [], [], []
    for _, grp in df.groupby("series_id", sort=False):
        v_out, t_out, info = train_for_series(grp)
        val_frames.append(v_out)
        test_frames.append(t_out)
        meta_list.append(info)

    val_all = pd.concat(val_frames, ignore_index=True)
    test_all = pd.concat(test_frames, ignore_index=True)

    for col in ["pred_naive", "pred_prophet", "pred_xgboost_24h", "pred_xgboost_1h"]:
        if test_all[col].isna().any() or val_all[col].isna().any():
            raise ValueError(f"NaNs detected in predictions column {col}")

    val_all.to_parquet(MODELS_DIR / "val_predictions.parquet", index=False)
    test_all.to_parquet(MODELS_DIR / "test_predictions.parquet", index=False)

    with open(MODELS_DIR / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "features_1h": XGB_FEATURES_1H,
                "features_24h": XGB_FEATURES_24H,
                "series": meta_list,
            },
            f,
            indent=2,
        )

    logger.info("Stage 5 complete: saved models and predictions to %s", MODELS_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Stage 5 failed")
        sys.exit(1)
