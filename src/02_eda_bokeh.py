"""Stage 2: Interactive Bokeh exploratory visualizations saved as standalone HTML."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

from bokeh.embed import file_html
from bokeh.layouts import column, gridplot
from bokeh.models import (
    BasicTicker,
    ColorBar,
    ColumnDataSource,
    HoverTool,
    LinearColorMapper,
    PrintfTickFormatter,
)
from bokeh.palettes import Category10, Viridis256
from bokeh.plotting import figure
from bokeh.resources import INLINE
import holidays
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
FIGURES_DIR = BASE_DIR / "reports" / "figures"

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
BOROUGH_COLORS = {
    "Manhattan": "#1f77b4",
    "Queens": "#ff7f0e",
    "Brooklyn": "#2ca02c",
    "Bronx": "#d62728",
    "Staten Island": "#9467bd",
    "EWR": "#8c564b",
}


def save_bokeh_html(layout, out_path: Path, title: str) -> None:
    """Save a Bokeh figure/layout as a self-contained HTML file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = file_html(layout, INLINE, title=title)
    out_path.write_text(html, encoding="utf-8")
    logger.info("Saved Bokeh plot: %s", out_path)


def build_seasonality_plots(hourly_city: pd.DataFrame, year: int) -> None:
    """1. Daily & weekly seasonality: Weekday vs Weekend curve + Hour x Day-of-Week heatmap."""
    df = hourly_city.copy()
    df["hour"] = df["pickup_hour"].dt.hour
    df["dow"] = df["pickup_hour"].dt.dayofweek
    df["is_weekend"] = df["dow"] >= 5

    # Panel A: Average hourly demand by weekday vs weekend
    curve = (
        df.groupby(["is_weekend", "hour"], as_index=False)["trip_count"]
        .agg(mean_pickups="mean", median_pickups="median", std_pickups="std")
    )
    weekday_df = curve[~curve["is_weekend"]].sort_values("hour")
    weekend_df = curve[curve["is_weekend"]].sort_values("hour")

    src_wd = ColumnDataSource(
        {
            "hour": weekday_df["hour"],
            "mean_pickups": weekday_df["mean_pickups"],
            "median_pickups": weekday_df["median_pickups"],
            "label": ["Weekday (Mon–Fri)"] * len(weekday_df),
        }
    )
    src_we = ColumnDataSource(
        {
            "hour": weekend_df["hour"],
            "mean_pickups": weekend_df["mean_pickups"],
            "median_pickups": weekend_df["median_pickups"],
            "label": ["Weekend (Sat–Sun)"] * len(weekend_df),
        }
    )

    p1 = figure(
        title=f"NYC Yellow Taxi Citywide Hourly Demand Profile ({year}): Weekday vs. Weekend",
        x_axis_label="Hour of Day (0–23)",
        y_axis_label="Average Pickups per Hour",
        width=820,
        height=380,
        tools="pan,wheel_zoom,box_zoom,reset,save",
    )
    l1 = p1.line("hour", "mean_pickups", source=src_wd, line_width=3, color="#1f77b4", legend_label="Weekday (Mon–Fri)")
    c1 = p1.scatter("hour", "mean_pickups", source=src_wd, size=6, color="#1f77b4")
    l2 = p1.line("hour", "mean_pickups", source=src_we, line_width=3, color="#ff7f0e", line_dash="dashed", legend_label="Weekend (Sat–Sun)")
    c2 = p1.scatter("hour", "mean_pickups", source=src_we, size=6, color="#ff7f0e", marker="triangle")

    p1.add_tools(
        HoverTool(
            renderers=[c1, c2],
            tooltips=[
                ("Day Type", "@label"),
                ("Hour", "@hour:00"),
                ("Mean Pickups/h", "@mean_pickups{0,0}"),
                ("Median Pickups/h", "@median_pickups{0,0}"),
            ],
        )
    )
    p1.xaxis.ticker = list(range(0, 24, 2))
    p1.yaxis.formatter = PrintfTickFormatter(format="%'d")
    p1.legend.location = "top_left"
    p1.legend.click_policy = "hide"
    p1.title.text_font_size = "13pt"

    # Panel B: Hour-of-Day x Day-of-Week Heatmap
    hm = df.groupby(["dow", "hour"], as_index=False)["trip_count"].mean()
    hm["dow_name"] = hm["dow"].map(lambda d: DOW_NAMES[d])
    hm["hour_str"] = hm["hour"].astype(str).str.zfill(2)

    mapper = LinearColorMapper(
        palette=Viridis256,
        low=float(hm["trip_count"].min()),
        high=float(hm["trip_count"].max()),
    )
    src_hm = ColumnDataSource(hm)

    p2 = figure(
        title=f"Hour-of-Day × Day-of-Week Demand Heatmap ({year}) — Source: NYC TLC Yellow Taxi Records",
        x_range=[str(h).zfill(2) for h in range(24)],
        y_range=list(reversed(DOW_NAMES)),
        x_axis_label="Hour of Day",
        y_axis_label="Day of Week",
        width=820,
        height=360,
        tools="hover,save,reset",
        tooltips=[
            ("Day", "@dow_name"),
            ("Hour", "@hour_str:00"),
            ("Mean Pickups/h", "@trip_count{0,0}"),
        ],
    )
    p2.rect(
        x="hour_str",
        y="dow_name",
        width=1,
        height=1,
        source=src_hm,
        fill_color={"field": "trip_count", "transform": mapper},
        line_color=None,
    )
    color_bar = ColorBar(
        color_mapper=mapper,
        ticker=BasicTicker(desired_num_ticks=6),
        formatter=PrintfTickFormatter(format="%'d"),
        label_standoff=8,
        title="Pickups/h",
    )
    p2.add_layout(color_bar, "right")
    p2.title.text_font_size = "13pt"

    layout = column(p1, p2)
    save_bokeh_html(layout, FIGURES_DIR / "eda_daily_weekly_seasonality.html", "NYC Taxi Seasonality (Bokeh)")

    # Static high-DPI PNG companion for slides/notebook
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 8.2))
    ax1.plot(weekday_df["hour"], weekday_df["mean_pickups"], marker="o", linewidth=2.5, color="#1f77b4", label="Weekday (Mon–Fri)")
    ax1.plot(weekend_df["hour"], weekend_df["mean_pickups"], marker="^", linestyle="--", linewidth=2.5, color="#ff7f0e", label="Weekend (Sat–Sun)")
    ax1.set_title(f"NYC Yellow Taxi Citywide Hourly Demand Profile ({year}): Weekday vs. Weekend", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Hour of Day (0–23)")
    ax1.set_ylabel("Average Pickups / Hour")
    ax1.set_xticks(range(0, 24, 2))
    ax1.grid(alpha=0.3)
    ax1.legend()

    piv = hm.pivot(index="dow", columns="hour", values="trip_count").loc[range(7), range(24)]
    im = ax2.imshow(piv.values, aspect="auto", cmap="viridis")
    ax2.set_yticks(range(7))
    ax2.set_yticklabels(DOW_NAMES)
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_xlabel("Hour of Day")
    ax2.set_ylabel("Day of Week")
    ax2.set_title(f"Hour-of-Day × Day-of-Week Demand Heatmap ({year}) — Source: NYC TLC", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax2, label="Pickups / Hour")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_daily_weekly_seasonality.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_top_zones_plot(agg: pd.DataFrame, year: int) -> None:
    """2. Ranked horizontal bar chart of Top 15 pickup zones colored by borough."""
    zone_totals = (
        agg.groupby(["PULocationID", "Zone", "Borough"], as_index=False)
        .agg(
            total_trips=("trip_count", "sum"),
            mean_hourly=("trip_count", "mean"),
            total_fare=("sum_fare", "sum"),
            total_distance=("sum_distance", "sum"),
        )
        .sort_values("total_trips", ascending=False)
        .head(15)
        .copy()
    )
    zone_totals["avg_fare"] = zone_totals["total_fare"] / zone_totals["total_trips"]
    zone_totals["avg_dist"] = zone_totals["total_distance"] / zone_totals["total_trips"]
    zone_totals["label"] = zone_totals.apply(lambda r: f"{r['Zone']} (#{int(r['PULocationID'])})", axis=1)
    zone_totals["color"] = zone_totals["Borough"].map(lambda b: BOROUGH_COLORS.get(b, "#7f7f7f"))
    zone_totals["total_millions"] = zone_totals["total_trips"] / 1e6

    # Reverse order so top zone appears at top of horizontal chart
    zone_plot = zone_totals.iloc[::-1].reset_index(drop=True)
    src = ColumnDataSource(zone_plot)

    p = figure(
        y_range=list(zone_plot["label"]),
        title=f"Top 15 Busiest NYC Yellow Taxi Pickup Zones ({year}) — Source: NYC TLC",
        x_axis_label="Total Annual Clean Pickups (Trips)",
        y_axis_label="Taxi Zone (LocationID)",
        width=860,
        height=520,
        tools="pan,wheel_zoom,reset,save",
    )
    bars = p.hbar(
        y="label",
        right="total_trips",
        height=0.72,
        color="color",
        legend_field="Borough",
        source=src,
    )
    p.add_tools(
        HoverTool(
            renderers=[bars],
            tooltips=[
                ("Zone", "@Zone"),
                ("Borough", "@Borough"),
                ("LocationID", "@PULocationID"),
                ("Total Pickups", "@total_trips{0,0}"),
                ("Share (M)", "@total_millions{0.00}M"),
                ("Avg Fare", "$@avg_fare{0.00}"),
                ("Avg Distance", "@avg_dist{0.00} mi"),
            ],
        )
    )
    p.xaxis.formatter = PrintfTickFormatter(format="%'d")
    p.legend.location = "bottom_right"
    p.legend.title = "Borough"
    p.title.text_font_size = "13pt"

    save_bokeh_html(p, FIGURES_DIR / "eda_top15_zones.html", "Top 15 NYC Taxi Pickup Zones (Bokeh)")

    # Static high-DPI PNG companion for slides/notebook
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.barh(zone_plot["label"], zone_plot["total_trips"] / 1e6, color=zone_plot["color"], height=0.72)
    ax.set_xlabel("Total Annual Clean Pickups (Millions)")
    ax.set_title(f"Top 15 Busiest NYC Yellow Taxi Pickup Zones ({year}) — Source: NYC TLC", fontsize=12, fontweight="bold")
    for idx, val in enumerate(zone_plot["total_trips"] / 1e6):
        ax.text(val + 0.03, idx, f"{val:.2f}M", va="center", fontsize=8.5)
    ax.set_xlim(0, float((zone_plot["total_trips"] / 1e6).max()) * 1.13)
    ax.grid(axis="x", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BOROUGH_COLORS[b]) for b in zone_plot["Borough"].unique() if b in BOROUGH_COLORS]
    labels = [b for b in zone_plot["Borough"].unique() if b in BOROUGH_COLORS]
    ax.legend(handles, labels, title="Borough", loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_top15_zones.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_holiday_effects_plot(hourly_city: pd.DataFrame, year: int) -> None:
    """3. Compare major US/NYC holidays against matching non-holiday weekdays."""
    df = hourly_city.copy()
    df["date"] = df["pickup_hour"].dt.date
    df["hour"] = df["pickup_hour"].dt.hour
    df["dow"] = df["pickup_hour"].dt.dayofweek
    df["month"] = df["pickup_hour"].dt.month

    us_ny_holidays = holidays.country_holidays("US", subdiv="NY", years=[year])
    df["is_holiday"] = df["date"].isin(us_ny_holidays)

    target_holidays = [
        ("New Year's Day", pd.Timestamp(f"{year}-01-01").date()),
        ("Independence Day (July 4th)", pd.Timestamp(f"{year}-07-04").date()),
        ("Thanksgiving Day", None),
        ("Christmas Day", pd.Timestamp(f"{year}-12-25").date()),
    ]
    # Find Thanksgiving in the year via holidays package
    for d, name in us_ny_holidays.items():
        if "Thanksgiving" in name:
            target_holidays[2] = ("Thanksgiving Day", d)
            break

    panels = []
    for title_name, hdate in target_holidays:
        if hdate is None:
            continue
        h_dow = hdate.weekday()
        h_month = hdate.month

        hol_hourly = df[df["date"] == hdate].sort_values("hour")[["hour", "trip_count"]].rename(
            columns={"trip_count": "holiday_pickups"}
        )
        # Matching non-holiday weekdays in the same month (same day-of-week, not a holiday)
        baseline = (
            df[(df["month"] == h_month) & (df["dow"] == h_dow) & (~df["is_holiday"])]
            .groupby("hour", as_index=False)["trip_count"]
            .mean()
            .rename(columns={"trip_count": "baseline_pickups"})
        )
        merged = hol_hourly.merge(baseline, on="hour", how="inner")
        merged["pct_diff"] = 100.0 * (merged["holiday_pickups"] - merged["baseline_pickups"]) / merged["baseline_pickups"].clip(lower=1)
        merged["date_str"] = str(hdate)
        merged["dow_name"] = DOW_NAMES[h_dow]

        src = ColumnDataSource(merged)
        p = figure(
            title=f"{title_name} ({hdate}, {DOW_NAMES[h_dow]}) vs. Non-Holiday {DOW_NAMES[h_dow]}s",
            x_axis_label="Hour of Day",
            y_axis_label="Pickups / Hour",
            width=450,
            height=330,
            tools="pan,wheel_zoom,reset,save",
        )
        l_base = p.line("hour", "baseline_pickups", source=src, line_width=2.5, color="#4c78a8", legend_label="Matching Non-Holiday Weekday")
        l_hol = p.line("hour", "holiday_pickups", source=src, line_width=2.8, color="#e45756", legend_label=title_name)
        s_hol = p.scatter("hour", "holiday_pickups", source=src, size=5, color="#e45756")

        p.add_tools(
            HoverTool(
                renderers=[s_hol],
                tooltips=[
                    ("Holiday", f"{title_name} (@date_str)"),
                    ("Hour", "@hour:00"),
                    ("Holiday Pickups", "@holiday_pickups{0,0}"),
                    ("Baseline Pickups", "@baseline_pickups{0,0}"),
                    ("Difference", "@pct_diff{+0.1f}%"),
                ],
            )
        )
        p.xaxis.ticker = list(range(0, 24, 3))
        p.yaxis.formatter = PrintfTickFormatter(format="%'d")
        p.legend.location = "top_left"
        p.legend.label_text_font_size = "8pt"
        p.title.text_font_size = "10.5pt"
        panels.append(p)

    grid = gridplot([panels[:2], panels[2:4]], toolbar_location="right")
    save_bokeh_html(grid, FIGURES_DIR / "eda_holiday_effects.html", "NYC Taxi Holiday Effects (Bokeh)")

    # Static high-DPI PNG companion for slides/notebook
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharey=True)
    for ax, (title_name, hdate) in zip(axes.flat, [t for t in target_holidays if t[1] is not None]):
        h_dow = hdate.weekday()
        h_month = hdate.month
        hol_h = df[df["date"] == hdate].sort_values("hour")[["hour", "trip_count"]]
        base_h = (
            df[(df["month"] == h_month) & (df["dow"] == h_dow) & (~df["is_holiday"])]
            .groupby("hour", as_index=False)["trip_count"]
            .mean()
        )
        ax.plot(base_h["hour"], base_h["trip_count"], color="#4c78a8", linewidth=2, label=f"Non-Holiday {DOW_NAMES[h_dow]}s")
        ax.plot(hol_h["hour"], hol_h["trip_count"], color="#e45756", linewidth=2.3, marker="o", markersize=3.5, label=title_name)
        ax.set_title(f"{title_name} ({hdate})", fontsize=10.5, fontweight="bold")
        ax.set_xticks(range(0, 24, 4))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Holiday Demand Shocks vs. Matching Non-Holiday Weekdays ({year}) — Source: NYC TLC", fontsize=12.5, fontweight="bold")
    fig.supylabel("Pickups / Hour")
    fig.supxlabel("Hour of Day")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_holiday_effects.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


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

    # Continuous citywide hourly series for accurate seasonality & holiday comparisons
    full_idx = pd.date_range(f"{year}-01-01 00:00:00", f"{year}-12-31 23:00:00", freq="h")
    hourly_city = (
        agg.groupby("pickup_hour", as_index=False)["trip_count"]
        .sum()
        .set_index("pickup_hour")
        .reindex(full_idx, fill_value=0)
        .rename_axis("pickup_hour")
        .reset_index()
    )

    build_seasonality_plots(hourly_city, year)
    build_top_zones_plot(agg, year)
    build_holiday_effects_plot(hourly_city, year)
    logger.info("Stage 2 complete: all Bokeh HTML visualizations written to %s", FIGURES_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Stage 2 failed")
        sys.exit(1)
