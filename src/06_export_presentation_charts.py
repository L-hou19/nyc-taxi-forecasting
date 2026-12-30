"""Export 300-DPI, editorial-grade presentation figures into reports/figures/presentation/
using consistent Carlito typography and the NYC mobility color palette.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

import holidays
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
OUT_DIR = BASE_DIR / "reports" / "figures" / "presentation"

# Strict semantic palette matching app/dashboard.py
INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
AMBER = "#D97706"
BLUE = "#2563EB"
TEAL = "#0D9488"
ORANGE = "#EA580C"
GRAY = "#94A3B8"
CORAL = "#EF4444"

FONT_FAMILY = "Carlito"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [FONT_FAMILY, "Liberation Sans", "DejaVu Sans"],
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "axes.labelsize": 12.5,
        "axes.titlesize": 13.5,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    }
)


def style_ax(ax, grid_axis: str = "y") -> None:
    """Apply clean Economist/McKinsey spine & light grid styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.9)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def export_slide2_charts(agg: pd.DataFrame, hourly_city: pd.DataFrame) -> None:
    """Slide 2: Weekday vs Weekend curve + Top 10 Pickup Zones."""
    df = hourly_city.copy()
    df["hour"] = df["pickup_hour"].dt.hour
    df["is_weekend"] = df["pickup_hour"].dt.day_of_week >= 5

    curve = df.groupby(["is_weekend", "hour"], as_index=False)["y"].mean()
    wd = curve[~curve["is_weekend"]].sort_values("hour")
    we = curve[curve["is_weekend"]].sort_values("hour")

    # 2A: Weekday vs Weekend Curve
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style_ax(ax, "y")
    ax.axvspan(0, 2.3, color="#FEF3C7", alpha=0.65, zorder=0)
    ax.text(1.15, 7650, "Weekend\nLate-Night\nLeisure", ha="center", va="top", fontsize=9.5, fontweight="bold", color=AMBER)

    ax.plot(wd["hour"], wd["y"], color=BLUE, linewidth=2.8, marker="o", markersize=4.5, label="Weekday (Mon–Fri)")
    ax.plot(we["hour"], we["y"], color=AMBER, linewidth=2.6, linestyle="--", marker="^", markersize=4.5, label="Weekend (Sat–Sun)")

    trough_val = float(wd.loc[wd["hour"] == 3, "y"].values[0])
    peak_val = float(wd.loc[wd["hour"] == 18, "y"].values[0])
    ax.scatter([3, 18], [trough_val, peak_val], color=INK, s=42, zorder=5)
    ax.annotate(
        f"03:00 Trough\n({trough_val:,.0f}/h)",
        xy=(3, trough_val),
        xytext=(4.3, 3000),
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1, connectionstyle="arc3,rad=0.15"),
        fontsize=10,
        fontweight="bold",
        color=INK,
        bbox=dict(fc="#FFFFFF", ec="none", pad=1.2),
    )
    ax.annotate(
        f"18:00 Peak\n({peak_val:,.0f}/h)",
        xy=(18, peak_val),
        xytext=(13.2, peak_val + 450),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
        fontsize=10,
        fontweight="bold",
        color=BLUE,
    )

    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_ylim(0, 9300)
    ax.set_ylabel("Average Pickups / Hour")
    ax.set_xlabel("Hour of Day (NYC Local Time)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.24, 0.99), frameon=False, fontsize=10.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pres_s2_weekday_weekend.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2B: Top 10 Pickup Zones
    top10 = (
        agg.groupby(["PULocationID", "Zone", "Borough"], as_index=False)["trip_count"]
        .sum()
        .sort_values("trip_count", ascending=False)
        .head(10)
        .iloc[::-1]
        .reset_index(drop=True)
    )
    top10["millions"] = top10["trip_count"] / 1e6
    top10["label"] = top10["Zone"].str.replace("Times Sq/Theatre District", "Times Sq / Theatre").str.slice(0, 25)
    colors = [AMBER if b == "Queens" else BLUE for b in top10["Borough"]]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style_ax(ax, "x")
    bars = ax.barh(top10["label"], top10["millions"], color=colors, height=0.68)
    for bar, val in zip(bars, top10["millions"]):
        ax.text(val + 0.03, bar.get_y() + bar.get_height() / 2, f"{val:.2f}M", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.set_xlim(0, float(top10["millions"].max()) * 1.18)
    ax.set_xlabel("Annual Clean Pickups (Millions)")
    handles = [mpatches.Patch(color=BLUE, label="Manhattan"), mpatches.Patch(color=AMBER, label="Queens Airports")]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pres_s2_top10_zones.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Exported Slide 2 presentation charts")


def export_slide3_holiday_chart(hourly_city: pd.DataFrame, year: int) -> None:
    """Slide 3: 2x2 Holiday Demand Shocks with inline % drop badges."""
    df = hourly_city.copy()
    df["date"] = df["pickup_hour"].dt.date
    df["hour"] = df["pickup_hour"].dt.hour
    df["dow"] = df["pickup_hour"].dt.day_of_week
    df["month"] = df["pickup_hour"].dt.month

    us_ny = holidays.country_holidays("US", subdiv="NY", years=[year])
    df["is_holiday"] = df["date"].isin(us_ny)

    tg_date = next(d for d, n in us_ny.items() if "Thanksgiving" in n)
    targets = [
        ("Christmas Day", pd.Timestamp(f"{year}-12-25").date(), "Full Day -61%\n18:00 -69%"),
        ("July 4th", pd.Timestamp(f"{year}-07-04").date(), "Full Day -48%\n18:00 -58%"),
        ("Thanksgiving Day", tg_date, "Full Day -46%\n18:00 -58%"),
        ("New Year's Day", pd.Timestamp(f"{year}-01-01").date(), "18:00 Peak -45%\nNYE 00–03h Surge"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2), sharey=True)
    for ax, (title_name, hdate, badge) in zip(axes.flat, targets):
        style_ax(ax, "y")
        hol_h = df[df["date"] == hdate].sort_values("hour").reset_index(drop=True)
        base_h = (
            df[(df["month"] == hdate.month) & (df["dow"] == hdate.weekday()) & (~df["is_holiday"])]
            .groupby("hour", as_index=False)["y"]
            .mean()
            .sort_values("hour")
            .reset_index(drop=True)
        )
        ax.plot(base_h["hour"].to_numpy(), base_h["y"].to_numpy(), color=BLUE, linewidth=2.0, alpha=0.85, label="Normal Weekday")
        ax.plot(hol_h["hour"].to_numpy(), hol_h["y"].to_numpy(), color=CORAL, linewidth=2.4, label=title_name)
        ax.fill_between(hol_h["hour"].to_numpy(), hol_h["y"].to_numpy(), base_h["y"].to_numpy(), where=(base_h["y"].to_numpy() > hol_h["y"].to_numpy()), color=CORAL, alpha=0.08)

        ax.set_title(f"{title_name} ({hdate:%b %d})", fontsize=11.5, fontweight="bold", pad=6)
        ax.text(
            0.03,
            0.94,
            badge,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=CORAL,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FECACA", lw=0.8),
        )
        ax.set_xticks(range(0, 24, 6))
        ax.set_xticklabels([f"{h:02d}h" for h in range(0, 24, 6)])

    axes[0, 0].set_ylabel("Pickups / Hour")
    axes[1, 0].set_ylabel("Pickups / Hour")
    axes[1, 0].set_xlabel("Hour of Day")
    axes[1, 1].set_xlabel("Hour of Day")
    handles = [
        plt.Line2D([0], [0], color=BLUE, lw=2.2, label="Matching Non-Holiday Weekday"),
        plt.Line2D([0], [0], color=CORAL, lw=2.4, label="Holiday Demand"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUT_DIR / "pres_s3_holiday_shocks.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Exported Slide 3 holiday shocks chart")


def export_slide4_mae_chart(overall: pd.DataFrame) -> None:
    """Slide 4: Clean split-scale MAE comparison (Citywide top + Top 5 Zones bottom)."""
    models = ["Seasonal-Naive", "Prophet", "XGBoost_24h", "XGBoost_1h"]
    labels = ["Weekly Baseline", "Prophet (Tuned)", "24h Shift XGBoost", "1h Live XGBoost"]
    colors = [GRAY, ORANGE, TEAL, BLUE]

    fig, (ax_city, ax_zones) = plt.subplots(
        2, 1, figsize=(6.3, 4.9), gridspec_kw={"height_ratios": [1.0, 2.7]}
    )

    # Top panel: Citywide MAE horizontal bars
    style_ax(ax_city, "x")
    city_sub = overall[overall["series_id"] == "citywide"].set_index("model").loc[models]
    y_pos = np.arange(len(models))
    bars = ax_city.barh(y_pos, city_sub["mae"], color=colors, height=0.64)
    for bar, val in zip(bars, city_sub["mae"]):
        ax_city.text(val + 22, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}", va="center", fontsize=10, fontweight="bold", color=INK)
    ax_city.set_yticks(y_pos)
    ax_city.set_yticklabels(labels, fontsize=10)
    ax_city.set_xlim(0, 1380)
    ax_city.set_title("Citywide MAE (Pickups / Hour, Lower = Better)", fontsize=11.5, fontweight="bold", loc="left")

    # Bottom panel: Top 5 Zones grouped bars
    style_ax(ax_zones, "y")
    zone_ids = ["zone_237", "zone_161", "zone_132", "zone_236", "zone_162"]
    zone_names = ["Upper East S.\n(#237)", "Midtown Ctr\n(#161)", "JFK Airport\n(#132)", "Upper East N.\n(#236)", "Midtown East\n(#162)"]
    x = np.arange(len(zone_ids))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for off, m_name, lbl, col in zip(offsets, models, labels, colors):
        vals = [float(overall[(overall["series_id"] == z) & (overall["model"] == m_name)]["mae"].values[0]) for z in zone_ids]
        bars_z = ax_zones.bar(x + off, vals, width=w, color=col, label=lbl)
        if m_name in ("XGBoost_24h", "XGBoost_1h"):
            for b, v in zip(bars_z, vals):
                ax_zones.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

    ax_zones.set_xticks(x)
    ax_zones.set_xticklabels(zone_names, fontsize=10)
    ax_zones.set_ylim(0, 116)
    ax_zones.set_ylabel("MAE (Pickups / Hour)")
    ax_zones.set_title("Top 5 Commercial Zones MAE", fontsize=11.5, fontweight="bold", loc="left")
    ax_zones.legend(ncol=2, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=9)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "pres_s4_mae_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Exported Slide 4 MAE comparison chart")


def export_slide5_climax(test_df: pd.DataFrame) -> None:
    """Slide 5: Hero Thanksgiving Collapse Chart (Nov 27 – Nov 29)."""
    city = test_df[test_df["series_id"] == "citywide"].sort_values("pickup_hour")
    win = city[(city["pickup_hour"] >= "2024-11-27 00:00:00") & (city["pickup_hour"] <= "2024-11-29 23:00:00")].copy()
    shock_ts = pd.Timestamp("2024-11-28 18:00:00")
    shock_row = win[win["pickup_hour"] == shock_ts].iloc[0]

    fig, ax = plt.subplots(figsize=(12.0, 4.7))
    style_ax(ax, "y")

    h_start, h_end = pd.Timestamp("2024-11-28 00:00:00"), pd.Timestamp("2024-11-29 00:00:00")
    ax.axvspan(h_start, h_end, color="#FEE2E2", alpha=0.45, zorder=0)
    ax.text(pd.Timestamp("2024-11-28 01:00:00"), 11300, "Thanksgiving Day (Nov 28)", fontsize=10.5, fontweight="bold", color=CORAL)

    ax.plot(win["pickup_hour"], win["pred_naive"], color=GRAY, linewidth=1.8, linestyle=":", label="Weekly Baseline (Naive)")
    ax.plot(win["pickup_hour"], win["pred_prophet"], color=ORANGE, linewidth=2.1, linestyle="--", label="Prophet (Tuned)")
    ax.plot(win["pickup_hour"], win["pred_xgboost_24h"], color=TEAL, linewidth=2.1, label="24h Shift XGBoost")
    ax.plot(win["pickup_hour"], win["pred_xgboost_1h"], color=BLUE, linewidth=2.9, label="1h Live XGBoost (Winner)")
    ax.plot(win["pickup_hour"], win["y"], color=INK, linewidth=2.9, label="Actual Street Demand")

    ax.scatter([shock_ts], [float(shock_row["y"])], color=CORAL, s=68, zorder=7)
    ax.annotate(
        f"Nov 28, 18:00 Peak Divergence\n"
        f"Actual: {shock_row['y']:,.0f}   |   1h XGBoost: {shock_row['pred_xgboost_1h']:,.0f} (+8%)\n"
        f"24h XGBoost: {shock_row['pred_xgboost_24h']:,.0f}   |   Prophet: {shock_row['pred_prophet']:,.0f}\n"
        f"Weekly Baseline: {shock_row['pred_naive']:,.0f} (+6,549 cabs)",
        xy=(shock_ts, float(shock_row["y"])),
        xytext=(pd.Timestamp("2024-11-29 00:30:00"), 8000),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.45", fc="#FFFFFF", ec=BLUE, lw=1.2),
        fontsize=9.8,
        color=INK,
        zorder=8,
    )

    ax.set_ylim(0, 12100)
    ax.set_ylabel("Citywide Pickups / Hour")
    ax.set_xlabel("Date & Hour (NYC Local Time)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.11), frameon=False, fontsize=10.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pres_s5_climax_thanksgiving.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Exported Slide 5 climax chart")


def export_slide6_shap_charts(shap_1h: pd.DataFrame, feat_df: pd.DataFrame, test_df: pd.DataFrame, features_1h: list[str]) -> None:
    """Slide 6: Custom spotless Thanksgiving Waterfall + Human-Readable Global Drivers."""
    ts = pd.Timestamp("2024-11-28 18:00:00")
    s_row = shap_1h[(shap_1h["series_id"] == "citywide") & (shap_1h["pickup_hour"] == ts)].iloc[0]
    f_row = feat_df[(feat_df["series_id"] == "citywide") & (feat_df["pickup_hour"] == ts)].iloc[0]
    p_row = test_df[(test_df["series_id"] == "citywide") & (test_df["pickup_hour"] == ts)].iloc[0]

    base_val = float(s_row["base_value"])
    actual_val = float(p_row["y"])
    pred_val = float(p_row["pred_xgboost_1h"])

    label_map = {
        "lag_1": lambda v: f"Last Hour Demand ({v:,.0f})",
        "lag_24": lambda v: f"Yesterday Same Hr ({v:,.0f})",
        "lag_168": lambda v: f"Prev Week Same Hr ({v:,.0f})",
        "rolling_mean_3h": lambda v: f"3h Rolling Avg ({v:,.0f})",
        "rolling_mean_24h": lambda v: f"24h Rolling Avg ({v:,.0f})",
        "rolling_mean_168h": lambda v: f"Weekly Rolling Avg ({v:,.0f})",
        "rolling_std_24h": lambda v: f"24h Volatility ({v:,.0f})",
        "hour": lambda v: f"Hour of Day ({int(round(v)):02d}:00)",
        "hour_cos": lambda v: f"Time-of-Day Cycle (cos={0.0 if abs(v) < 0.005 else v:+.2f})",
        "hour_sin": lambda v: f"Time-of-Day Cycle (sin={0.0 if abs(v) < 0.005 else v:+.2f})",
        "day_of_week": lambda v: "Day of Week (Thu)",
        "is_holiday": lambda v: f"US Holiday ({'Yes' if v >= 0.5 else 'No'})",
        "month": lambda v: "Month (Nov)",
        "precipitation": lambda v: f"Precipitation ({v:.1f} mm)",
    }

    contribs = pd.Series({c: float(s_row[f"shap_{c}"]) for c in features_1h})
    top8_idx = contribs.abs().sort_values(ascending=False).head(8).index.tolist()
    other_sum = float(contribs.drop(index=top8_idx).sum())

    steps = []
    for feat in top8_idx:
        val = float(f_row[feat])
        lbl = label_map[feat](val) if feat in label_map else feat
        steps.append((lbl, float(contribs[feat])))
    steps.append((f"Other {len(features_1h) - 8} Signals", other_sum))

    # Build waterfall coordinates from top to bottom
    running = base_val
    y_labels, starts, widths, bar_colors, annots = [], [], [], [], []
    cum_ends = [base_val]
    for lbl, delta in steps:
        y_labels.append(lbl)
        starts.append(running)
        widths.append(delta)
        bar_colors.append(BLUE if delta >= 0 else CORAL)
        annots.append(f"{delta:+,.0f}")
        running += delta
        cum_ends.append(running)

    # Reverse so largest top item is at top of plot
    n = len(steps)
    y_pos = np.arange(n)[::-1]

    fig, ax = plt.subplots(figsize=(6.8, 4.9))
    style_ax(ax, "x")
    ax.axvline(base_val, color=MUTED, linestyle="--", linewidth=1.1, zorder=1)
    ax.axvline(running, color=BLUE, linestyle="-", linewidth=1.4, zorder=1)

    for idx in range(n):
        yp = y_pos[idx]
        left = min(starts[idx], starts[idx] + widths[idx])
        w = abs(widths[idx])
        ax.barh(yp, w, left=left, height=0.62, color=bar_colors[idx], zorder=3)
        # Connector from end of current bar to next bar
        if idx < n - 1:
            end_x = starts[idx] + widths[idx]
            ax.plot([end_x, end_x], [yp - 0.31, yp - 0.69], color="#CBD5E1", linewidth=1.0, zorder=2)

        # Place delta label cleanly beside bar with white halo so vertical guide never cuts through digits
        if widths[idx] >= 0:
            ax.text(
                starts[idx] + widths[idx] + 30,
                yp,
                annots[idx],
                va="center",
                ha="left",
                fontsize=10,
                fontweight="bold",
                color=BLUE,
                bbox=dict(fc="#FFFFFF", ec="none", pad=0.8),
                zorder=5,
            )
        else:
            ax.text(
                starts[idx] + widths[idx] - 30,
                yp,
                annots[idx],
                va="center",
                ha="right",
                fontsize=10,
                fontweight="bold",
                color=CORAL,
                bbox=dict(fc="#FFFFFF", ec="none", pad=0.8),
                zorder=5,
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=10.5)
    ax.set_xlim(3900, 5680)
    ax.set_xlabel("Citywide Pickups / Hour")
    ax.set_title(
        f"Base {base_val:,.0f}  ->  Forecast {pred_val:,.0f}  |  Actual {actual_val:,.0f}",
        fontsize=12,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=18,
    )
    ax.text(base_val - 22, n - 0.25, f"Baseline: {base_val:,.0f}", ha="right", va="bottom", fontsize=9.5, fontweight="bold", color=MUTED)
    ax.text(running + 22, n - 0.25, f"Forecast: {pred_val:,.0f}", ha="left", va="bottom", fontsize=9.5, fontweight="bold", color=BLUE)
    ax.set_ylim(-0.7, n + 0.35)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pres_s6_shap_waterfall.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 6B: Global Top 10 Mean |SHAP| Drivers (Human-Readable Business Labels)
    global_labels = {
        "lag_1": "Last Hour Demand (1h Lag)",
        "lag_168": "Prev Week Same Hour (168h Lag)",
        "lag_24": "Yesterday Same Hour (24h Lag)",
        "hour_cos": "Time-of-Day Cycle (Cos)",
        "hour": "Hour of Day (0–23)",
        "rolling_mean_3h": "3-Hour Rolling Momentum",
        "day_of_week": "Day of Week",
        "rolling_std_24h": "24-Hour Demand Volatility",
        "month": "Calendar Month",
        "hour_sin": "Time-of-Day Cycle (Sin)",
        "day_of_month": "Day of Month",
        "rolling_mean_24h": "24-Hour Rolling Mean",
        "dow_sin": "Weekly Cycle (Sin)",
        "rolling_mean_168h": "7-Day Rolling Baseline",
        "precipitation": "Hourly Precipitation (mm)",
    }
    city_shap = shap_1h[shap_1h["series_id"] == "citywide"]
    mean_abs = pd.Series({c: float(city_shap[f"shap_{c}"].abs().mean()) for c in features_1h})
    top10_g = mean_abs.sort_values(ascending=False).head(10).iloc[::-1]

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    style_ax(ax, "x")
    g_names = [global_labels.get(c, c) for c in top10_g.index]
    g_colors = [BLUE if "Lag" in lbl or "Momentum" in lbl else TEAL for lbl in g_names]
    bars = ax.barh(g_names, top10_g.values, color=g_colors, height=0.65)
    for bar, v in zip(bars, top10_g.values):
        ax.text(v + 14, bar.get_y() + bar.get_height() / 2, f"{v:,.0f}", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.set_xlim(0, float(top10_g.max()) * 1.18)
    ax.set_xlabel("Mean |SHAP Impact| (Pickups / Hour)")
    handles = [
        mpatches.Patch(color=BLUE, label="Recent Street Momentum"),
        mpatches.Patch(color=TEAL, label="Calendar & Volatility Context"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pres_s6_global_shap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Exported Slide 6 custom waterfall and global SHAP charts")


def export_slide7_hourly_mae(test_df: pd.DataFrame) -> None:
    """Slide 7 Left: Clean MAE by Hour of Day across all 4 models."""
    city = test_df[test_df["series_id"] == "citywide"].sort_values("pickup_hour").copy()
    series_cfg = [
        ("pred_prophet", "Prophet (Tuned)", ORANGE, "--", 2.1),
        ("pred_naive", "Weekly Baseline (Naive)", GRAY, ":", 2.0),
        ("pred_xgboost_24h", "24h Shift XGBoost", TEAL, "-", 2.2),
        ("pred_xgboost_1h", "1h Live XGBoost", BLUE, "-", 2.9),
    ]

    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    style_ax(ax, "y")
    for col, lbl, color, ls, lw in series_cfg:
        hmae = city.assign(err=np.abs(city["y"] - city[col])).groupby("hour", as_index=False)["err"].mean()
        ax.plot(hmae["hour"], hmae["err"], color=color, linestyle=ls, linewidth=lw, marker="o", markersize=4, label=lbl)

    ax.text(
        0.50,
        0.96,
        "-83.5% Holiday Error vs. Baseline",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
        color=BLUE,
        bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec=BLUE, lw=1.0),
    )
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_ylim(0, 2050)
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Mean Absolute Error (Pickups / Hour)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.87), frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=9.2)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pres_s7_hourly_mae.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Exported Slide 7 hourly MAE chart")


def export_slide7_dash_preview(test_df: pd.DataFrame, shap_1h: pd.DataFrame, feat_df: pd.DataFrame, overall: pd.DataFrame) -> None:
    """Slide 7 Right: Clean browser-framed Dash preview rendered directly from real Nov 25-Dec 1 outputs."""
    win = test_df[
        (test_df["series_id"] == "citywide")
        & (test_df["pickup_hour"] >= "2024-11-25 00:00:00")
        & (test_df["pickup_hour"] <= "2024-12-01 23:00:00")
    ].sort_values("pickup_hour").copy()

    fig = plt.figure(figsize=(6.8, 4.9), facecolor="#F8FAFC")
    gs = fig.add_gridspec(3, 2, height_ratios=[0.55, 1.55, 1.25], hspace=0.46, wspace=0.38, left=0.16, right=0.94, top=0.90, bottom=0.09)

    # Browser chrome top bar
    fig.patches.append(mpatches.FancyBboxPatch((0.015, 0.015), 0.97, 0.97, boxstyle="round,pad=0.01,rounding_size=0.02", transform=fig.transFigure, facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.2, zorder=-1))
    fig.text(0.045, 0.945, "● ● ●   http://127.0.0.1:8050  —  NYC Yellow Taxi Live Operations Dashboard", fontsize=8.8, fontweight="bold", color=MUTED)

    # Row 0: KPI mini-cards strip across full width
    ax_kpi = fig.add_subplot(gs[0, :])
    ax_kpi.axis("off")
    ax_kpi.set_xlim(0, 1)
    ax_kpi.set_ylim(0, 1)
    city_xgb1 = overall[(overall["series_id"] == "citywide") & (overall["model"] == "XGBoost_1h")].iloc[0]
    kpis = [
        ("WINNING MODEL", "XGBoost_1h", BLUE),
        ("TEST MAE", f"{city_xgb1['mae']:,.1f}", TEAL),
        ("TEST sMAPE", f"{city_xgb1['smape_pct']:.1f}%", AMBER),
        ("WINDOW PEAK", "Nov 27, 17:00", INK),
    ]
    for i, (kt, kv, kc) in enumerate(kpis):
        x0 = i * 0.256
        rect = mpatches.FancyBboxPatch((x0, 0.06), 0.228, 0.86, boxstyle="round,pad=0.012,rounding_size=0.07", facecolor="#F8FAFC", edgecolor=GRID, linewidth=0.9)
        ax_kpi.add_patch(rect)
        ax_kpi.text(x0 + 0.018, 0.68, kt, fontsize=6.6, fontweight="bold", color=MUTED)
        ax_kpi.text(x0 + 0.018, 0.22, kv, fontsize=9.4, fontweight="bold", color=kc)

    # Row 1: Main Forecast vs Actuals (Nov 25 - Dec 1)
    ax_ts = fig.add_subplot(gs[1, :])
    style_ax(ax_ts, "y")
    ax_ts.axvspan(pd.Timestamp("2024-11-28 00:00"), pd.Timestamp("2024-11-29 00:00"), color="#FEE2E2", alpha=0.55)
    ax_ts.plot(win["pickup_hour"], win["pred_naive"], color=GRAY, lw=1.0, ls=":", label="Naive")
    ax_ts.plot(win["pickup_hour"], win["pred_prophet"], color=ORANGE, lw=1.2, ls="--", label="Prophet")
    ax_ts.plot(win["pickup_hour"], win["pred_xgboost_1h"], color=BLUE, lw=1.7, label="XGB_1h")
    ax_ts.plot(win["pickup_hour"], win["y"], color=INK, lw=1.6, label="Actual")
    ax_ts.set_title("Citywide Forecast vs. Actuals (Nov 25 – Dec 1)", fontsize=9.2, fontweight="bold", loc="left", pad=4)
    ax_ts.tick_params(labelsize=7.5)
    ax_ts.set_xticks([pd.Timestamp(d) for d in ["2024-11-25", "2024-11-27", "2024-11-28", "2024-11-30", "2024-12-01"]])
    ax_ts.set_xticklabels(["Nov 25", "Nov 27", "Nov 28", "Nov 30", "Dec 1"])
    ax_ts.legend(ncol=4, loc="upper right", frameon=False, fontsize=7.2)

    # Row 2 Left: Local SHAP bars for 2024-11-28 18:00
    ax_sh = fig.add_subplot(gs[2, 0])
    style_ax(ax_sh, "x")
    ts_tg = pd.Timestamp("2024-11-28 18:00:00")
    s_row = shap_1h[(shap_1h["series_id"] == "citywide") & (shap_1h["pickup_hour"] == ts_tg)].iloc[0]
    feats_short = [
        ("Prev Wk (10,812)", float(s_row["shap_lag_168"])),
        ("Last Hr (4,554)", float(s_row["shap_lag_1"])),
        ("24h Vol (1,896)", float(s_row["shap_rolling_std_24h"])),
        ("3h Avg (4,960)", float(s_row["shap_rolling_mean_3h"])),
        ("Holiday (Yes)", float(s_row["shap_is_holiday"])),
    ][::-1]
    ax_sh.barh([x[0] for x in feats_short], [x[1] for x in feats_short], color=[BLUE if x[1] >= 0 else CORAL for x in feats_short], height=0.6)
    ax_sh.axvline(0, color=MUTED, lw=0.8)
    ax_sh.set_title("Local SHAP (Nov 28, 18:00)", fontsize=8.5, fontweight="bold", loc="left", pad=4)
    ax_sh.tick_params(labelsize=7.2)

    # Row 2 Right: Weather & Holiday Context
    ax_w = fig.add_subplot(gs[2, 1])
    style_ax(ax_w, "y")
    ax_w.axvspan(pd.Timestamp("2024-11-28 00:00"), pd.Timestamp("2024-11-29 00:00"), color="#FEE2E2", alpha=0.55)
    ax_w.plot(win["pickup_hour"], win["temperature_2m"], color=AMBER, lw=1.4, label="Temp °C")
    ax_w2 = ax_w.twinx()
    ax_w2.bar(win["pickup_hour"], win["precipitation"], width=0.04, color=BLUE, alpha=0.45, label="Precip mm")
    ax_w2.set_ylim(0, 2.5)
    ax_w2.spines["top"].set_visible(False)
    ax_w2.tick_params(labelsize=7.0)
    ax_w.set_title("Weather & Holiday Context", fontsize=8.5, fontweight="bold", loc="left", pad=4)
    ax_w.tick_params(labelsize=7.2)
    ax_w.set_xticks([pd.Timestamp("2024-11-26"), pd.Timestamp("2024-11-28"), pd.Timestamp("2024-11-30")])
    ax_w.set_xticklabels(["Nov 26", "Nov 28", "Nov 30"])

    plt.savefig(OUT_DIR / "pres_s7_dash_preview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Exported Slide 7 live Dash preview frame")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / "dataset_metadata.json", encoding="utf-8") as f:
        ds_meta = json.load(f)
    with open(MODELS_DIR / "training_metadata.json", encoding="utf-8") as f:
        train_meta = json.load(f)

    agg = pd.read_parquet(PROCESSED_DIR / "hourly_zone_trips.parquet")
    hourly_city = pd.read_parquet(PROCESSED_DIR / "hourly_citywide.parquet")
    hourly_city["pickup_hour"] = pd.to_datetime(hourly_city["pickup_hour"])
    overall = pd.read_csv(MODELS_DIR / "metrics_overall.csv")
    test_df = pd.read_parquet(MODELS_DIR / "test_predictions.parquet")
    test_df["pickup_hour"] = pd.to_datetime(test_df["pickup_hour"])
    shap_1h = pd.read_parquet(MODELS_DIR / "shap_values_all_test.parquet")
    shap_1h["pickup_hour"] = pd.to_datetime(shap_1h["pickup_hour"])
    feat_df = pd.read_parquet(PROCESSED_DIR / "features_all_series.parquet")
    feat_df["pickup_hour"] = pd.to_datetime(feat_df["pickup_hour"])

    export_slide2_charts(agg, hourly_city)
    export_slide3_holiday_chart(hourly_city, int(ds_meta["year"]))
    export_slide4_mae_chart(overall)
    export_slide5_climax(test_df)
    export_slide6_shap_charts(shap_1h, feat_df, test_df, train_meta["features_1h"])
    export_slide7_hourly_mae(test_df)
    export_slide7_dash_preview(test_df, shap_1h, feat_df, overall)
    logger.info("All 300-DPI presentation charts written to %s", OUT_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Presentation chart export failed")
        sys.exit(1)
