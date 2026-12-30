"""Stage 6: Compute MAE, RMSE, MAPE, sMAPE (overall & sliced across Seasonal-Naive,
Prophet, XGBoost_24h, and XGBoost_1h), generate interactive Plotly evaluation charts,
Prophet component breakdown, and SHAP explanations.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

MODEL_COLS = {
    "Seasonal-Naive": "pred_naive",
    "Prophet": "pred_prophet",
    "XGBoost_24h": "pred_xgboost_24h",
    "XGBoost_1h": "pred_xgboost_1h",
}

MODEL_COLORS = {
    "Actual": "#111827",
    "Seasonal-Naive": "#94a3b8",
    "Prophet": "#f97316",
    "XGBoost_24h": "#10b981",
    "XGBoost_1h": "#2563eb",
}


def safe_write_plotly(fig: go.Figure, html_path: Path) -> None:
    """Save Plotly figure as interactive HTML."""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    logger.info("Saved Plotly HTML: %s", html_path.name)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, MAPE (on y > 0), and symmetric MAPE (sMAPE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))

    pos_mask = y_true > 0
    if pos_mask.any():
        mape = float(np.mean(np.abs(y_true[pos_mask] - y_pred[pos_mask]) / y_true[pos_mask]) * 100.0)
    else:
        mape = float("nan")

    denom = np.abs(y_true) + np.abs(y_pred)
    nz_mask = denom > 0
    if nz_mask.any():
        smape = float(np.mean(2.0 * np.abs(y_true[nz_mask] - y_pred[nz_mask]) / denom[nz_mask]) * 100.0)
    else:
        smape = 0.0

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2) if not np.isnan(mape) else None,
        "smape_pct": round(smape, 2),
        "zero_demand_hours": int((~pos_mask).sum()),
        "n_hours": int(len(y_true)),
    }


def evaluate_metrics(test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute overall and sliced metrics across all series and all 4 models."""
    overall_rows = []
    sliced_rows = []

    test_df = test_df.copy()
    test_df["is_rush_hour"] = (
        (test_df["is_weekend"] == 0)
        & (test_df["hour"].isin([7, 8, 9, 17, 18, 19]))
    )

    for (sid, sname), grp in test_df.groupby(["series_id", "series_name"], sort=False):
        y = grp["y"].to_numpy()
        for model_name, col in MODEL_COLS.items():
            m = compute_regression_metrics(y, grp[col].to_numpy())
            overall_rows.append({"series_id": sid, "series_name": sname, "model": model_name, **m})

        slices = {
            "Peak Rush Hours (Weekday 7–9, 17–19)": grp[grp["is_rush_hour"]],
            "Off-Peak Hours": grp[~grp["is_rush_hour"]],
            "Holidays (Nov–Dec)": grp[grp["is_holiday"] == 1],
            "Normal Days (Non-Holiday)": grp[grp["is_holiday"] == 0],
        }
        for slice_name, sgrp in slices.items():
            if sgrp.empty:
                continue
            ys = sgrp["y"].to_numpy()
            for model_name, col in MODEL_COLS.items():
                m = compute_regression_metrics(ys, sgrp[col].to_numpy())
                sliced_rows.append(
                    {
                        "series_id": sid,
                        "series_name": sname,
                        "slice": slice_name,
                        "model": model_name,
                        **m,
                    }
                )

    overall_df = pd.DataFrame(overall_rows)
    sliced_df = pd.DataFrame(sliced_rows)
    overall_df.to_csv(MODELS_DIR / "metrics_overall.csv", index=False)
    sliced_df.to_csv(MODELS_DIR / "metrics_sliced.csv", index=False)

    # Log before-vs-after Prophet comparison if pre-audit metrics exist
    before_path = MODELS_DIR / "metrics_overall_before_audit.csv"
    if before_path.exists():
        before_df = pd.read_csv(before_path)
        b_pro = before_df[before_df["model"] == "Prophet"][["series_id", "series_name", "mae", "rmse", "mape_pct", "smape_pct"]].rename(
            columns={"mae": "old_mae", "rmse": "old_rmse", "mape_pct": "old_mape_pct", "smape_pct": "old_smape_pct"}
        )
        a_pro = overall_df[overall_df["model"] == "Prophet"][["series_id", "mae", "rmse", "mape_pct", "smape_pct"]].rename(
            columns={"mae": "new_mae", "rmse": "new_rmse", "mape_pct": "new_mape_pct", "smape_pct": "new_smape_pct"}
        )
        comp = b_pro.merge(a_pro, on="series_id")
        comp.to_csv(MODELS_DIR / "prophet_before_after.csv", index=False)
        logger.info("Saved Prophet before-vs-after audit to prophet_before_after.csv")

    logger.info("Saved overall and sliced metrics tables to %s", MODELS_DIR)
    return overall_df, sliced_df


def build_plotly_evaluation_charts(test_df: pd.DataFrame, overall_df: pd.DataFrame) -> None:
    """Create interactive Plotly comparison, time-series overlay, and residual charts."""
    model_order = ["Seasonal-Naive", "Prophet", "XGBoost_24h", "XGBoost_1h"]
    series_order = overall_df["series_name"].drop_duplicates().tolist()
    short_names = {s: s.split(" (")[0][:22] for s in series_order}
    comp_df = overall_df.copy()
    comp_df["short_name"] = comp_df["series_name"].map(short_names)

    # 1. Model Comparison Bar Charts (MAE, RMSE, MAPE across zones for all 4 models)
    fig_comp = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("MAE (Pickups/Hour, Lower=Better)", "RMSE (Pickups/Hour, Lower=Better)", "MAPE % on y>0 (Lower=Better)"),
        horizontal_spacing=0.08,
    )
    for model_name in model_order:
        sub = comp_df[comp_df["model"] == model_name]
        color = MODEL_COLORS[model_name]
        fig_comp.add_trace(
            go.Bar(name=model_name, x=sub["short_name"], y=sub["mae"], marker_color=color, legendgroup=model_name),
            row=1,
            col=1,
        )
        fig_comp.add_trace(
            go.Bar(name=model_name, x=sub["short_name"], y=sub["rmse"], marker_color=color, legendgroup=model_name, showlegend=False),
            row=1,
            col=2,
        )
        fig_comp.add_trace(
            go.Bar(name=model_name, x=sub["short_name"], y=sub["mape_pct"], marker_color=color, legendgroup=model_name, showlegend=False),
            row=1,
            col=3,
        )

    fig_comp.update_layout(
        title="Horizon & Model Comparison Across Citywide & Top 5 Zones (Test Set: Nov–Dec)",
        barmode="group",
        template="plotly_white",
        height=540,
        width=1280,
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5),
    )
    fig_comp.update_xaxes(tickangle=25)
    safe_write_plotly(fig_comp, FIGURES_DIR / "plotly_model_comparison.html")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    x = np.arange(len(series_order))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for ax, metric_col, title_lbl in zip(axes, ["mae", "rmse", "mape_pct"], ["MAE (Pickups/Hour)", "RMSE (Pickups/Hour)", "MAPE % (y > 0)"]):
        for offset, m_name in zip(offsets, model_order):
            sub = comp_df[comp_df["model"] == m_name].set_index("series_name").loc[series_order]
            ax.bar(x + offset, sub[metric_col], width=w, color=MODEL_COLORS[m_name], label=m_name)
        ax.set_xticks(x)
        ax.set_xticklabels([short_names[s] for s in series_order], rotation=28, ha="right", fontsize=8.5)
        ax.set_title(title_lbl, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Horizon & Model Comparison Across Citywide & Top 5 NYC Zones (Test: Nov–Dec)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "plotly_model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Interactive Time-Series Overlay with Range Slider (Citywide)
    city = test_df[test_df["series_id"] == "citywide"].sort_values("pickup_hour")
    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(x=city["pickup_hour"], y=city["y"], name="Actual Pickups", line=dict(color=MODEL_COLORS["Actual"], width=2)))
    fig_ts.add_trace(go.Scatter(x=city["pickup_hour"], y=city["pred_naive"], name="Seasonal-Naive", line=dict(color=MODEL_COLORS["Seasonal-Naive"], width=1.3, dash="dot")))
    fig_ts.add_trace(go.Scatter(x=city["pickup_hour"], y=city["pred_prophet"], name="Prophet (Tuned)", line=dict(color=MODEL_COLORS["Prophet"], width=1.8, dash="dash")))
    fig_ts.add_trace(go.Scatter(x=city["pickup_hour"], y=city["pred_xgboost_24h"], name="XGBoost_24h (Day-Ahead)", line=dict(color=MODEL_COLORS["XGBoost_24h"], width=1.8)))
    fig_ts.add_trace(go.Scatter(x=city["pickup_hour"], y=city["pred_xgboost_1h"], name="XGBoost_1h (Operational)", line=dict(color=MODEL_COLORS["XGBoost_1h"], width=2)))

    fig_ts.update_layout(
        title="Citywide Hourly Taxi Demand Forecast vs. Actuals (Test Period: Nov–Dec)",
        xaxis_title="Pickup Hour",
        yaxis_title="Pickups per Hour",
        template="plotly_white",
        hovermode="x unified",
        height=560,
        width=1150,
        xaxis=dict(
            rangeslider=dict(visible=True),
            rangeselector=dict(
                buttons=[
                    dict(count=7, label="1w", step="day", stepmode="backward"),
                    dict(count=14, label="2w", step="day", stepmode="backward"),
                    dict(count=1, label="1m", step="month", stepmode="backward"),
                    dict(step="all", label="All Test"),
                ]
            ),
        ),
    )
    safe_write_plotly(fig_ts, FIGURES_DIR / "plotly_timeseries_overlay.html")

    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.plot(city["pickup_hour"], city["y"], color=MODEL_COLORS["Actual"], linewidth=1.3, label="Actual Pickups", alpha=0.9)
    ax.plot(city["pickup_hour"], city["pred_naive"], color=MODEL_COLORS["Seasonal-Naive"], linewidth=1.0, linestyle=":", label="Seasonal-Naive", alpha=0.8)
    ax.plot(city["pickup_hour"], city["pred_prophet"], color=MODEL_COLORS["Prophet"], linewidth=1.1, linestyle="--", label="Prophet", alpha=0.85)
    ax.plot(city["pickup_hour"], city["pred_xgboost_24h"], color=MODEL_COLORS["XGBoost_24h"], linewidth=1.1, label="XGBoost_24h", alpha=0.85)
    ax.plot(city["pickup_hour"], city["pred_xgboost_1h"], color=MODEL_COLORS["XGBoost_1h"], linewidth=1.2, label="XGBoost_1h", alpha=0.9)
    ax.set_title("Citywide Hourly Taxi Demand Forecast vs. Actuals (Test Period: Nov–Dec)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Pickups / Hour")
    ax.grid(alpha=0.3)
    ax.legend(ncol=5, loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "plotly_timeseries_overlay.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Residual Distribution & Error-by-Hour Diagnostics (Citywide)
    fig_res = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Residual Distribution (Actual - Predicted)", "Mean Absolute Error (MAE) by Hour of Day"),
        horizontal_spacing=0.10,
    )
    for model_name in model_order:
        col = MODEL_COLS[model_name]
        res = city["y"] - city[col]
        fig_res.add_trace(
            go.Histogram(x=res, name=model_name, opacity=0.5, nbinsx=60, marker_color=MODEL_COLORS[model_name], legendgroup=model_name),
            row=1,
            col=1,
        )
        hourly_mae = city.assign(abs_err=np.abs(res)).groupby("hour", as_index=False)["abs_err"].mean()
        fig_res.add_trace(
            go.Scatter(
                x=hourly_mae["hour"],
                y=hourly_mae["abs_err"],
                mode="lines+markers",
                name=model_name,
                line=dict(color=MODEL_COLORS[model_name], width=2.4),
                legendgroup=model_name,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig_res.update_layout(
        title="Citywide Residual Diagnostics & Hourly Error Profile (Test Set: Nov–Dec)",
        barmode="overlay",
        template="plotly_white",
        height=480,
        width=1150,
    )
    fig_res.update_xaxes(title_text="Residual (Actual - Predicted)", row=1, col=1)
    fig_res.update_xaxes(title_text="Hour of Day (0–23)", dtick=2, row=1, col=2)
    fig_res.update_yaxes(title_text="Hour Count", row=1, col=1)
    fig_res.update_yaxes(title_text="MAE (Pickups/Hour)", row=1, col=2)
    safe_write_plotly(fig_res, FIGURES_DIR / "plotly_residuals_diagnostics.html")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for model_name in model_order:
        col = MODEL_COLS[model_name]
        res = city["y"] - city[col]
        ax1.hist(res, bins=55, alpha=0.40, color=MODEL_COLORS[model_name], label=model_name)
        hourly_mae = city.assign(abs_err=np.abs(res)).groupby("hour", as_index=False)["abs_err"].mean()
        ax2.plot(hourly_mae["hour"], hourly_mae["abs_err"], marker="o", markersize=4, linewidth=2.1, color=MODEL_COLORS[model_name], label=model_name)
    ax1.set_title("Residual Distribution (Actual - Predicted)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Residual (Pickups/Hour)")
    ax1.set_ylabel("Hour Count")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.set_title("Mean Absolute Error (MAE) by Hour of Day", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Hour of Day (0–23)")
    ax2.set_ylabel("MAE (Pickups/Hour)")
    ax2.set_xticks(range(0, 24, 2))
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.suptitle("Citywide Residual Diagnostics & Hourly Error Profile (Test Set: Nov–Dec)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "plotly_residuals_diagnostics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_prophet_components_chart(city_prophet_cfg: dict) -> None:
    """Visualize Prophet decomposed components (trend, daily, weekly, holidays, weather regressors)."""
    comp = pd.read_parquet(MODELS_DIR / "prophet_components_citywide.parquet")
    comp["ds"] = pd.to_datetime(comp["ds"])
    comp["hour"] = comp["ds"].dt.hour
    comp["dow"] = comp["ds"].dt.day_of_week

    mode = city_prophet_cfg.get("seasonality_mode", "additive")
    unit_lbl = "Multiplier (%)" if mode == "multiplicative" else "Pickups/Hour"
    scale = 100.0 if mode == "multiplicative" else 1.0

    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    daily_profile = comp.groupby("hour", as_index=False)["daily"].mean()
    weekly_profile = comp.groupby("dow", as_index=False)["weekly"].mean()
    weekly_profile["dow_name"] = weekly_profile["dow"].map(lambda d: dow_labels[d])

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            "Trend Component (Pickups/Hour)",
            f"Daily Seasonality ({unit_lbl})",
            f"Weekly Seasonality ({unit_lbl})",
            f"US Holiday Effect ({unit_lbl})",
            f"Temperature Regressor ({unit_lbl})",
            f"Precipitation Regressor ({unit_lbl})",
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )
    fig.add_trace(go.Scatter(x=comp["ds"], y=comp["trend"], name="Trend", line=dict(color="#2563eb")), row=1, col=1)
    fig.add_trace(go.Scatter(x=daily_profile["hour"], y=daily_profile["daily"] * scale, name="Daily", line=dict(color="#0d9488", width=2.5)), row=1, col=2)
    fig.add_trace(go.Bar(x=weekly_profile["dow_name"], y=weekly_profile["weekly"] * scale, name="Weekly", marker_color="#7c3aed"), row=2, col=1)
    fig.add_trace(go.Scatter(x=comp["ds"], y=comp["holidays"] * scale, name="Holidays", line=dict(color="#dc2626")), row=2, col=2)
    if "temperature_2m" in comp.columns:
        fig.add_trace(go.Scatter(x=comp["ds"], y=comp["temperature_2m"] * scale, name="Temperature", line=dict(color="#f59e0b")), row=3, col=1)
    if "precipitation" in comp.columns:
        fig.add_trace(go.Scatter(x=comp["ds"], y=comp["precipitation"] * scale, name="Precipitation", line=dict(color="#0284c7")), row=3, col=2)

    fig.update_layout(
        title=f"Prophet Component Decomposition ({mode.title()} Mode) — Citywide Test Set (Nov–Dec)",
        template="plotly_white",
        showlegend=False,
        height=850,
        width=1150,
    )
    safe_write_plotly(fig, FIGURES_DIR / "plotly_prophet_components.html")

    mfig, axes = plt.subplots(3, 2, figsize=(13, 9.2))
    axes[0, 0].plot(comp["ds"], comp["trend"], color="#2563eb", linewidth=2)
    axes[0, 0].set_title("Trend Component (Pickups/Hour)", fontsize=10.5, fontweight="bold")
    axes[0, 1].plot(daily_profile["hour"], daily_profile["daily"] * scale, color="#0d9488", linewidth=2.2)
    axes[0, 1].set_title(f"Daily Seasonality ({unit_lbl})", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_xticks(range(0, 24, 3))
    axes[1, 0].bar(weekly_profile["dow_name"], weekly_profile["weekly"] * scale, color="#7c3aed")
    axes[1, 0].set_title(f"Weekly Seasonality ({unit_lbl})", fontsize=10.5, fontweight="bold")
    axes[1, 1].plot(comp["ds"], comp["holidays"] * scale, color="#dc2626", linewidth=1.6)
    axes[1, 1].set_title(f"US Holiday Effect ({unit_lbl}) — Note: Thanksgiving Unseen in Jan–Oct", fontsize=10.0, fontweight="bold")
    if "temperature_2m" in comp.columns:
        axes[2, 0].plot(comp["ds"], comp["temperature_2m"] * scale, color="#f59e0b", linewidth=1.5)
    axes[2, 0].set_title(f"Temperature Regressor ({unit_lbl})", fontsize=10.5, fontweight="bold")
    if "precipitation" in comp.columns:
        axes[2, 1].plot(comp["ds"], comp["precipitation"] * scale, color="#0284c7", linewidth=1.5)
    axes[2, 1].set_title(f"Precipitation Regressor ({unit_lbl})", fontsize=10.5, fontweight="bold")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    mfig.suptitle(f"Prophet Component Decomposition ({mode.title()} Mode) — Citywide Test Set (Nov–Dec)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "plotly_prophet_components.png", dpi=180, bbox_inches="tight")
    plt.close(mfig)


def compute_and_plot_shap(test_df: pd.DataFrame, features_1h: list[str], features_24h: list[str]) -> dict:
    """Compute SHAP values via TreeExplainer for XGBoost_1h and XGBoost_24h, and generate SHAP + Climax visuals."""
    feat_full = pd.read_parquet(PROCESSED_DIR / "features_all_series.parquet")
    feat_full["pickup_hour"] = pd.to_datetime(feat_full["pickup_hour"])
    feat_test = feat_full[feat_full["month"] >= 11].copy()

    shap_records_1h = []
    shap_records_24h = []
    city_shap_values = None
    city_X_test = None
    city_test_meta = None
    city_explainer_expected = None

    for sid, grp in feat_test.groupby("series_id", sort=False):
        grp = grp.sort_values("pickup_hour").reset_index(drop=True)

        # 1h SHAP
        m1 = XGBRegressor()
        m1.load_model(MODELS_DIR / f"xgboost_1h_{sid}.json")
        X_1h = grp[features_1h]
        exp1 = shap.TreeExplainer(m1)
        sv1 = exp1.shap_values(X_1h)
        base1 = float(np.atleast_1d(exp1.expected_value)[0])
        sv1_df = pd.DataFrame(sv1, columns=[f"shap_{c}" for c in features_1h])
        sv1_df["pickup_hour"] = grp["pickup_hour"].values
        sv1_df["series_id"] = sid
        sv1_df["base_value"] = base1
        shap_records_1h.append(sv1_df)

        # 24h SHAP
        m24 = XGBRegressor()
        m24.load_model(MODELS_DIR / f"xgboost_24h_{sid}.json")
        X_24h = grp[features_24h]
        exp24 = shap.TreeExplainer(m24)
        sv24 = exp24.shap_values(X_24h)
        base24 = float(np.atleast_1d(exp24.expected_value)[0])
        sv24_df = pd.DataFrame(sv24, columns=[f"shap_{c}" for c in features_24h])
        sv24_df["pickup_hour"] = grp["pickup_hour"].values
        sv24_df["series_id"] = sid
        sv24_df["base_value"] = base24
        shap_records_24h.append(sv24_df)

        if sid == "citywide":
            city_shap_values = sv1
            city_X_test = X_1h
            city_test_meta = grp
            city_explainer_expected = base1

    pd.concat(shap_records_1h, ignore_index=True).to_parquet(MODELS_DIR / "shap_values_all_test.parquet", index=False)
    pd.concat(shap_records_24h, ignore_index=True).to_parquet(MODELS_DIR / "shap_values_24h_all_test.parquet", index=False)
    logger.info("Saved 1h and 24h SHAP values for all 6 series test sets")

    # 1. Global Beeswarm Summary Plot (Citywide XGBoost_1h)
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(city_shap_values, city_X_test, show=False, max_display=15)
    plt.title("SHAP Global Feature Impact (Beeswarm) — Citywide XGBoost_1h", fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_beeswarm_citywide.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 2. Global Mean |SHAP| Importance Bar Plot
    plt.figure(figsize=(9.5, 5.8))
    shap.summary_plot(city_shap_values, city_X_test, plot_type="bar", show=False, max_display=15)
    plt.title("SHAP Mean |Contribution| Importance — Citywide XGBoost_1h", fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_importance_citywide.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 3. SHAP Dependence Plots (lag_168, hour, precipitation)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, feat_name in zip(axes, ["lag_168", "hour", "precipitation"]):
        shap.dependence_plot(feat_name, city_shap_values, city_X_test, ax=ax, show=False)
        ax.set_title(f"SHAP Dependence: {feat_name}", fontsize=11)
    plt.suptitle("XGBoost_1h SHAP Feature Dependence — Citywide Test Set", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_dependence_citywide.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 4. Local Waterfall #1: Normal Weekday Evening Rush Hour
    city_merged = city_test_meta.merge(
        test_df[test_df["series_id"] == "citywide"][["pickup_hour", "pred_naive", "pred_prophet", "pred_xgboost_24h", "pred_xgboost_1h"]],
        on="pickup_hour",
        how="left",
    )
    normal_rush_candidates = city_merged[
        (city_merged["is_holiday"] == 0)
        & (city_merged["is_weekend"] == 0)
        & (city_merged["hour"] == 18)
        & (city_merged["precipitation"] == 0)
    ]
    rush_idx = int(normal_rush_candidates.index[len(normal_rush_candidates) // 2])
    rush_row = city_merged.loc[rush_idx]

    exp_rush = shap.Explanation(
        values=city_shap_values[rush_idx],
        base_values=city_explainer_expected,
        data=city_X_test.iloc[rush_idx].values,
        feature_names=features_1h,
    )
    plt.figure(figsize=(10, 6.4))
    shap.plots.waterfall(exp_rush, max_display=12, show=False)
    plt.title(
        f"Local SHAP Waterfall — Normal Rush Hour ({rush_row['pickup_hour']:%Y-%m-%d %H:%M})\n"
        f"Actual={rush_row['y']:,.0f} | XGB_1h={rush_row['pred_xgboost_1h']:,.0f} | XGB_24h={rush_row['pred_xgboost_24h']:,.0f} | Prophet={rush_row['pred_prophet']:,.0f}",
        fontsize=10.5,
        pad=28,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_waterfall_rush_hour.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 5. Local Waterfall #2 & Climax: Thanksgiving Day Shock
    holiday_candidates = city_merged[city_merged["is_holiday"] == 1].copy()
    holiday_candidates["xgb_gain_over_naive"] = (
        np.abs(holiday_candidates["y"] - holiday_candidates["pred_naive"])
        - np.abs(holiday_candidates["y"] - holiday_candidates["pred_xgboost_1h"])
    )
    tg_candidates = holiday_candidates[holiday_candidates["holiday_name"].str.contains("Thanksgiving", na=False)]
    pool = tg_candidates if not tg_candidates.empty else holiday_candidates
    anom_idx = int(pool.sort_values("xgb_gain_over_naive", ascending=False).index[0])
    anom_row = city_merged.loc[anom_idx]

    exp_anom = shap.Explanation(
        values=city_shap_values[anom_idx],
        base_values=city_explainer_expected,
        data=city_X_test.iloc[anom_idx].values,
        feature_names=features_1h,
    )
    plt.figure(figsize=(10, 6.4))
    shap.plots.waterfall(exp_anom, max_display=12, show=False)
    hlabel = anom_row["holiday_name"] if anom_row["holiday_name"] else "Weather/Holiday Shock"
    plt.title(
        f"Local SHAP Waterfall — {hlabel} Shock ({anom_row['pickup_hour']:%Y-%m-%d %H:%M})\n"
        f"Actual={anom_row['y']:,.0f} | XGB_1h={anom_row['pred_xgboost_1h']:,.0f} | XGB_24h={anom_row['pred_xgboost_24h']:,.0f} | Prophet={anom_row['pred_prophet']:,.0f}",
        fontsize=10.5,
        pad=28,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_waterfall_anomaly.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 6. Climax Chart (72-hour Thanksgiving Window across all 4 models)
    shock_ts = pd.Timestamp(anom_row["pickup_hour"])
    win_start = shock_ts.floor("D") - pd.Timedelta(days=1)
    win_end = shock_ts.floor("D") + pd.Timedelta(days=2) - pd.Timedelta(hours=1)
    climax_df = city_merged[(city_merged["pickup_hour"] >= win_start) & (city_merged["pickup_hour"] <= win_end)].copy()

    fig_climax = go.Figure()
    fig_climax.add_trace(go.Scatter(x=climax_df["pickup_hour"], y=climax_df["y"], name="Actual Pickups", line=dict(color=MODEL_COLORS["Actual"], width=3)))
    fig_climax.add_trace(go.Scatter(x=climax_df["pickup_hour"], y=climax_df["pred_naive"], name="Seasonal-Naive", line=dict(color=MODEL_COLORS["Seasonal-Naive"], width=1.8, dash="dot")))
    fig_climax.add_trace(go.Scatter(x=climax_df["pickup_hour"], y=climax_df["pred_prophet"], name="Prophet (Tuned)", line=dict(color=MODEL_COLORS["Prophet"], width=2.1, dash="dash")))
    fig_climax.add_trace(go.Scatter(x=climax_df["pickup_hour"], y=climax_df["pred_xgboost_24h"], name="XGBoost_24h (Day-Ahead)", line=dict(color=MODEL_COLORS["XGBoost_24h"], width=2.2)))
    fig_climax.add_trace(go.Scatter(x=climax_df["pickup_hour"], y=climax_df["pred_xgboost_1h"], name="XGBoost_1h (Operational)", line=dict(color=MODEL_COLORS["XGBoost_1h"], width=2.8)))

    h_day_start = shock_ts.floor("D")
    h_day_end = h_day_start + pd.Timedelta(days=1)
    fig_climax.add_vrect(
        x0=h_day_start,
        x1=h_day_end,
        fillcolor="rgba(239, 68, 68, 0.08)",
        layer="below",
        line_width=0,
        annotation_text=f"{hlabel}",
        annotation_position="top left",
    )
    fig_climax.add_annotation(
        x=shock_ts,
        y=float(anom_row["y"]),
        text=(
            f"Peak Divergence ({shock_ts:%b %d %H:%M})<br>"
            f"Actual: {anom_row['y']:,.0f}<br>"
            f"XGB_1h: {anom_row['pred_xgboost_1h']:,.0f}<br>"
            f"XGB_24h: {anom_row['pred_xgboost_24h']:,.0f}<br>"
            f"Prophet: {anom_row['pred_prophet']:,.0f} | Naive: {anom_row['pred_naive']:,.0f}"
        ),
        showarrow=True,
        arrowhead=2,
        ax=55,
        ay=-65,
        bgcolor="rgba(255,255,255,0.94)",
        bordercolor="#2563eb",
    )
    fig_climax.update_layout(
        title=f"Climax: Horizon Ablation During the {hlabel} Demand Collapse",
        xaxis_title="Hour (NYC Local Time)",
        yaxis_title="Citywide Pickups per Hour",
        template="plotly_white",
        hovermode="x unified",
        height=540,
        width=1150,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="center", x=0.5),
    )
    safe_write_plotly(fig_climax, FIGURES_DIR / "climax_shock_comparison.html")

    cfig, cax = plt.subplots(figsize=(12.5, 5.2))
    cax.plot(climax_df["pickup_hour"], climax_df["y"], color=MODEL_COLORS["Actual"], linewidth=2.8, label="Actual Pickups")
    cax.plot(climax_df["pickup_hour"], climax_df["pred_naive"], color=MODEL_COLORS["Seasonal-Naive"], linewidth=1.8, linestyle=":", label="Seasonal-Naive")
    cax.plot(climax_df["pickup_hour"], climax_df["pred_prophet"], color=MODEL_COLORS["Prophet"], linewidth=2.0, linestyle="--", label="Prophet (Tuned)")
    cax.plot(climax_df["pickup_hour"], climax_df["pred_xgboost_24h"], color=MODEL_COLORS["XGBoost_24h"], linewidth=2.0, label="XGBoost_24h (Day-Ahead)")
    cax.plot(climax_df["pickup_hour"], climax_df["pred_xgboost_1h"], color=MODEL_COLORS["XGBoost_1h"], linewidth=2.6, label="XGBoost_1h (Operational)")
    cax.axvspan(h_day_start, h_day_end, color="#ef4444", alpha=0.08, label=f"{hlabel} Window")
    cax.scatter([shock_ts], [float(anom_row["y"])], color="#dc2626", zorder=6, s=55)
    cax.annotate(
        f"Peak Divergence ({shock_ts:%b %d %H:%M})\nActual: {anom_row['y']:,.0f} | XGB_1h: {anom_row['pred_xgboost_1h']:,.0f}\nXGB_24h: {anom_row['pred_xgboost_24h']:,.0f} | Prophet: {anom_row['pred_prophet']:,.0f}\nNaive: {anom_row['pred_naive']:,.0f}",
        xy=(shock_ts, float(anom_row["y"])),
        xytext=(shock_ts + pd.Timedelta(hours=5), float(anom_row["y"]) + 1850),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#2563eb", alpha=0.95),
        fontsize=8.5,
    )
    cax.set_title(f"Climax: Horizon Ablation During the {hlabel} Demand Collapse", fontsize=13, fontweight="bold", pad=32)
    cax.set_xlabel("Hour (NYC Local Time)")
    cax.set_ylabel("Citywide Pickups / Hour")
    cax.grid(alpha=0.3)
    cax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "climax_shock_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(cfig)

    return {
        "rush_hour_timestamp": str(rush_row["pickup_hour"]),
        "rush_hour_actual": float(rush_row["y"]),
        "rush_hour_pred_xgb_1h": round(float(rush_row["pred_xgboost_1h"]), 1),
        "rush_hour_pred_xgb_24h": round(float(rush_row["pred_xgboost_24h"]), 1),
        "rush_hour_pred_prophet": round(float(rush_row["pred_prophet"]), 1),
        "rush_hour_pred_naive": round(float(rush_row["pred_naive"]), 1),
        "anomaly_timestamp": str(anom_row["pickup_hour"]),
        "anomaly_label": str(hlabel),
        "anomaly_actual": float(anom_row["y"]),
        "anomaly_pred_xgb_1h": round(float(anom_row["pred_xgboost_1h"]), 1),
        "anomaly_pred_xgb_24h": round(float(anom_row["pred_xgboost_24h"]), 1),
        "anomaly_pred_prophet": round(float(anom_row["pred_prophet"]), 1),
        "anomaly_pred_naive": round(float(anom_row["pred_naive"]), 1),
    }


def main() -> None:
    test_path = MODELS_DIR / "test_predictions.parquet"
    meta_path = MODELS_DIR / "training_metadata.json"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing {test_path}; run src/04_train_models.py first.")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_parquet(test_path)
    test_df["pickup_hour"] = pd.to_datetime(test_df["pickup_hour"])
    with open(meta_path, encoding="utf-8") as f:
        train_meta = json.load(f)

    overall_df, sliced_df = evaluate_metrics(test_df)
    build_plotly_evaluation_charts(test_df, overall_df)

    city_meta = next(s for s in train_meta["series"] if s["series_id"] == "citywide")
    build_prophet_components_chart(city_meta["prophet_best_config"])
    shap_summary = compute_and_plot_shap(test_df, train_meta["features_1h"], train_meta["features_24h"])

    winners = (
        overall_df.sort_values(["series_id", "mae"])
        .groupby("series_id", as_index=False)
        .first()[["series_id", "series_name", "model", "mae", "rmse", "mape_pct", "smape_pct"]]
    )
    summary_payload = {
        "winners_by_series": winners.to_dict(orient="records"),
        "shap_case_studies": shap_summary,
    }
    with open(MODELS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    logger.info("Stage 6 complete! Evaluation charts, metrics, and SHAP explanations saved.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Stage 6 failed")
        sys.exit(1)
