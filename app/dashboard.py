"""Stage 7: Interactive Plotly Dash application for NYC Yellow Taxi Demand Forecasting
with dynamic zone, date-range, horizon ablation, and per-hour local SHAP explainability.
"""

from __future__ import annotations

import json
from pathlib import Path

from dash import Dash, Input, Output, callback, dcc, html
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

MODEL_COLS = {
    "XGBoost_1h": "pred_xgboost_1h",
    "XGBoost_24h": "pred_xgboost_24h",
    "Prophet": "pred_prophet",
    "Seasonal-Naive": "pred_naive",
}

MODEL_COLORS = {
    "Actual": "#0f172a",
    "XGBoost_1h": "#2563eb",
    "XGBoost_24h": "#10b981",
    "Prophet": "#f97316",
    "Seasonal-Naive": "#64748b",
}

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
GRAPH_CONFIG = {"displayModeBar": "hover", "displaylogo": False}

COUNT_FEATURE_LABELS = {
    "lag_1": "Lag 1h",
    "lag_24": "Lag 24h",
    "lag_168": "Lag 168h / Prev Week",
    "rolling_mean_3h": "3h Rolling Mean",
    "rolling_mean_24h": "24h Rolling Mean",
    "rolling_mean_168h": "168h Rolling Mean",
    "rolling_std_24h": "24h Rolling Std",
    "rolling_mean_24h_s24": "24h Rolling Mean (t-24h)",
    "rolling_mean_168h_s24": "168h Rolling Mean (t-24h)",
    "rolling_std_24h_s24": "24h Rolling Std (t-24h)",
}


def format_shap_feature_label(feat: str, val: float | int) -> str:
    """Format a raw feature name and value into a concise human-readable y-axis label."""
    if feat in COUNT_FEATURE_LABELS:
        return f"{COUNT_FEATURE_LABELS[feat]} ({float(val):,.0f})"
    if feat == "hour":
        return f"Hour ({int(round(float(val))):02d}:00)"
    if feat == "day_of_week":
        return f"Day of Week ({DOW_NAMES[int(round(float(val))) % 7]})"
    if feat == "day_of_month":
        return f"Day of Month ({int(round(float(val)))})"
    if feat == "month":
        return f"Month ({MONTH_NAMES[(int(round(float(val))) - 1) % 12]})"
    if feat == "is_weekend":
        return f"Weekend ({'Yes' if float(val) >= 0.5 else 'No'})"
    if feat == "hour_sin":
        return f"Hour Cycle (sin={float(val):+.2f})"
    if feat == "hour_cos":
        return f"Hour Cycle (cos={float(val):+.2f})"
    if feat == "dow_sin":
        return f"Weekday Cycle (sin={float(val):+.2f})"
    if feat == "dow_cos":
        return f"Weekday Cycle (cos={float(val):+.2f})"
    if feat == "is_holiday":
        return f"Holiday ({'Yes' if float(val) >= 0.5 else 'No'})"
    if feat == "is_holiday_eve":
        return f"Holiday Eve ({'Yes' if float(val) >= 0.5 else 'No'})"
    if feat == "is_holiday_after":
        return f"Day After Holiday ({'Yes' if float(val) >= 0.5 else 'No'})"
    if feat == "temperature_2m":
        return f"Temperature ({float(val):.1f}°C)"
    if feat == "precipitation":
        return f"Precipitation ({float(val):.1f} mm)"
    if feat == "snowfall":
        return f"Snowfall ({float(val):.1f} cm)"
    if feat == "wind_speed_10m":
        return f"Wind Speed ({float(val):.1f} km/h)"
    if feat == "weather_code":
        return f"Weather Code (WMO {int(round(float(val)))})"
    if feat == "is_heavy_rain_or_snow":
        return f"Heavy Rain/Snow ({'Yes' if float(val) >= 0.5 else 'No'})"
    return f"{feat} ({val})"


def _add_holiday_bands(fig: go.Figure, sub: pd.DataFrame) -> None:
    """Add subtle shaded vertical bands and labels for holidays in the selected window."""
    holidays_in_win = sub[sub["is_holiday"] == 1].copy()
    if holidays_in_win.empty:
        return
    holidays_in_win["date"] = holidays_in_win["pickup_hour"].dt.floor("D")
    for h_date, h_grp in holidays_in_win.groupby("date"):
        h_name = str(h_grp["holiday_name"].iloc[0])
        fig.add_vrect(
            x0=h_date,
            x1=h_date + pd.Timedelta(days=1),
            fillcolor="rgba(239, 68, 68, 0.08)",
            layer="below",
            line_width=0,
            annotation_text=h_name,
            annotation_position="top left",
        )


def load_dashboard_data():
    """Load precomputed test predictions, metrics, feature values, and 1h/24h SHAP values."""
    test_df = pd.read_parquet(MODELS_DIR / "test_predictions.parquet")
    test_df["pickup_hour"] = pd.to_datetime(test_df["pickup_hour"])

    feat_df = pd.read_parquet(PROCESSED_DIR / "features_all_series.parquet")
    feat_df["pickup_hour"] = pd.to_datetime(feat_df["pickup_hour"])
    feat_test = feat_df[feat_df["month"] >= 11].copy()

    overall_metrics = pd.read_csv(MODELS_DIR / "metrics_overall.csv")

    shap_1h = pd.read_parquet(MODELS_DIR / "shap_values_all_test.parquet")
    shap_1h["pickup_hour"] = pd.to_datetime(shap_1h["pickup_hour"])

    shap_24h = pd.read_parquet(MODELS_DIR / "shap_values_24h_all_test.parquet")
    shap_24h["pickup_hour"] = pd.to_datetime(shap_24h["pickup_hour"])

    with open(MODELS_DIR / "training_metadata.json", encoding="utf-8") as f:
        train_meta = json.load(f)

    return test_df, feat_test, overall_metrics, shap_1h, shap_24h, train_meta["features_1h"], train_meta["features_24h"]


TEST_DF, FEAT_TEST, OVERALL_METRICS, SHAP_1H, SHAP_24H, FEATURES_1H, FEATURES_24H = load_dashboard_data()

SERIES_OPTIONS = [
    {"label": row["series_name"], "value": row["series_id"]}
    for _, row in TEST_DF[["series_id", "series_name"]].drop_duplicates().iterrows()
]

MIN_DATE = TEST_DF["pickup_hour"].min().date()
MAX_DATE = TEST_DF["pickup_hour"].max().date()
DEFAULT_START = pd.Timestamp(f"{MIN_DATE.year}-11-25").date()
DEFAULT_END = pd.Timestamp(f"{MIN_DATE.year}-12-01").date()

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="NYC Yellow Taxi Demand Forecasting — Prophet vs. XGBoost",
)
server = app.server


def kpi_card(title: str, value_id: str, subtitle_id: str | None = None, accent: str = "primary") -> dbc.Card:
    body = [
        html.Div(title, className="text-muted text-uppercase fw-semibold", style={"fontSize": "0.75rem", "letterSpacing": "0.05em"}),
        html.H4(id=value_id, className=f"text-{accent} fw-bold mb-0 mt-1"),
    ]
    if subtitle_id:
        body.append(html.Small(id=subtitle_id, className="text-muted"))
    return dbc.Card(dbc.CardBody(body, className="py-2 px-3"), className="shadow-sm border-0 h-100")


app.layout = dbc.Container(
    [
        dbc.Row(
            dbc.Col(
                html.Div(
                    [
                        html.H2("NYC Yellow Taxi Hourly Demand Forecasting", className="fw-bold mb-1"),
                        html.P(
                            "Horizon & Model Comparison: 1h Operational XGBoost vs. 24h Day-Ahead XGBoost vs. Tuned Prophet vs. Seasonal-Naive",
                            className="text-muted mb-0",
                        ),
                    ],
                    className="py-3 border-bottom",
                )
            )
        ),
        # Controls Row
        dbc.Row(
            dbc.Col(
                dbc.Card(
                    dbc.CardBody(
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        html.Label("Zone / Aggregation Level", className="fw-semibold small mb-1"),
                                        dcc.Dropdown(
                                            id="zone-dropdown",
                                            options=SERIES_OPTIONS,
                                            value="citywide",
                                            clearable=False,
                                        ),
                                    ],
                                    md=3,
                                    className="mb-2 mb-md-0",
                                ),
                                dbc.Col(
                                    [
                                        html.Label("Test Period Date Range", className="fw-semibold small mb-1 d-block"),
                                        dcc.DatePickerRange(
                                            id="date-range-picker",
                                            min_date_allowed=MIN_DATE,
                                            max_date_allowed=MAX_DATE,
                                            start_date=DEFAULT_START,
                                            end_date=DEFAULT_END,
                                            display_format="YYYY-MM-DD",
                                        ),
                                    ],
                                    md=4,
                                    className="mb-2 mb-md-0",
                                ),
                                dbc.Col(
                                    [
                                        html.Label("Comparison Models Overlay", className="fw-semibold small mb-1"),
                                        dcc.Checklist(
                                            id="model-toggle",
                                            options=[
                                                {"label": " XGBoost_24h", "value": "XGBoost_24h"},
                                                {"label": " Prophet", "value": "Prophet"},
                                                {"label": " Seasonal-Naive", "value": "Seasonal-Naive"},
                                            ],
                                            value=["XGBoost_24h", "Prophet", "Seasonal-Naive"],
                                            inline=True,
                                            inputStyle={"marginRight": "5px", "marginLeft": "10px", "accentColor": "#2563eb"},
                                            className="pt-1",
                                        ),
                                    ],
                                    md=5,
                                ),
                            ],
                            className="g-3 align-items-end",
                        ),
                        className="py-3 px-3",
                    ),
                    className="bg-light border-0 shadow-sm",
                )
            ),
            className="my-3",
        ),
        # KPI Strip
        dbc.Row(
            [
                dbc.Col(kpi_card("Winning Model (Test Set)", "kpi-winner", "kpi-winner-sub", "primary"), md=3, sm=6, className="mb-2"),
                dbc.Col(kpi_card("Test MAE (Winner)", "kpi-mae", "kpi-mae-range", "success"), md=2, sm=6, className="mb-2"),
                dbc.Col(kpi_card("Test RMSE (Winner)", "kpi-rmse", None, "info"), md=2, sm=6, className="mb-2"),
                dbc.Col(kpi_card("Test MAPE (y > 0)", "kpi-mape", None, "warning"), md=2, sm=6, className="mb-2"),
                dbc.Col(kpi_card("Window Peak (Predicted)", "kpi-peak", "kpi-peak-val", "dark"), md=3, sm=12, className="mb-2"),
            ],
            className="mb-3 g-2",
        ),
        # Main Forecast Chart
        dbc.Row(
            dbc.Col(
                dbc.Card(
                    dbc.CardBody(
                        [
                            dcc.Graph(id="forecast-timeseries-graph", config=GRAPH_CONFIG),
                        ]
                    ),
                    className="shadow-sm border-0 mb-3",
                )
            )
        ),
        # Dynamic Local Explainability + Weather Strip
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                dbc.Row(
                                    [
                                        dbc.Col(html.H5("Local SHAP Demand Drivers", className="fw-bold mb-1"), md=5),
                                        dbc.Col(
                                            dcc.RadioItems(
                                                id="shap-model-radio",
                                                options=[
                                                    {"label": " XGBoost_1h", "value": "1h"},
                                                    {"label": " XGBoost_24h", "value": "24h"},
                                                ],
                                                value="1h",
                                                inline=True,
                                                inputStyle={"marginRight": "4px", "marginLeft": "10px", "accentColor": "#2563eb"},
                                                className="small fw-semibold",
                                            ),
                                            md=3,
                                        ),
                                        dbc.Col(
                                            dcc.Dropdown(
                                                id="shap-hour-dropdown",
                                                clearable=False,
                                                placeholder="Select hour in window...",
                                            ),
                                            md=4,
                                        ),
                                    ],
                                    className="align-items-center mb-1",
                                ),
                                html.P(id="shap-subtitle", className="text-muted small mb-2"),
                                dcc.Graph(id="shap-drivers-graph", config=GRAPH_CONFIG),
                            ]
                        ),
                        className="shadow-sm border-0 h-100",
                    ),
                    md=7,
                    className="mb-3",
                ),
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.H5("Weather & Holiday Context", className="fw-bold mb-1"),
                                html.P("Hourly Central Park temperature (°C) and precipitation (mm) in the selected window.", className="text-muted small mb-2"),
                                dcc.Graph(id="weather-context-graph", config=GRAPH_CONFIG),
                            ]
                        ),
                        className="shadow-sm border-0 h-100",
                    ),
                    md=5,
                    className="mb-3",
                ),
            ],
            className="g-3",
        ),
    ],
    fluid=True,
    className="px-4 pb-4",
)


def _filter_window(series_id: str, start_date: str, end_date: str) -> pd.DataFrame:
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(hours=23)
    sub = TEST_DF[
        (TEST_DF["series_id"] == series_id)
        & (TEST_DF["pickup_hour"] >= start_ts)
        & (TEST_DF["pickup_hour"] <= end_ts)
    ].sort_values("pickup_hour")
    if sub.empty:
        sub = TEST_DF[TEST_DF["series_id"] == series_id].sort_values("pickup_hour")
    return sub


@callback(
    Output("shap-hour-dropdown", "options"),
    Output("shap-hour-dropdown", "value"),
    Input("zone-dropdown", "value"),
    Input("date-range-picker", "start_date"),
    Input("date-range-picker", "end_date"),
)
def sync_hour_dropdown(series_id: str, start_date: str, end_date: str):
    """Populate hour dropdown for the chosen zone & date window, defaulting to predicted peak hour."""
    sub = _filter_window(series_id, start_date, end_date)
    z_metrics = OVERALL_METRICS[OVERALL_METRICS["series_id"] == series_id].sort_values("mae")
    winner_col = MODEL_COLS[str(z_metrics.iloc[0]["model"])]

    peak_ts = pd.Timestamp(sub.loc[sub[winner_col].idxmax(), "pickup_hour"])
    options = []
    for _, r in sub.iterrows():
        ts = pd.Timestamp(r["pickup_hour"])
        tag = " ★ Peak" if ts == peak_ts else (" [Holiday]" if r["is_holiday"] == 1 else "")
        options.append({"label": f"{ts:%Y-%m-%d %H:00}{tag}", "value": ts.isoformat()})
    return options, peak_ts.isoformat()


@callback(
    Output("kpi-winner", "children"),
    Output("kpi-winner-sub", "children"),
    Output("kpi-mae", "children"),
    Output("kpi-mae-range", "children"),
    Output("kpi-rmse", "children"),
    Output("kpi-mape", "children"),
    Output("kpi-peak", "children"),
    Output("kpi-peak-val", "children"),
    Output("forecast-timeseries-graph", "figure"),
    Output("weather-context-graph", "figure"),
    Input("zone-dropdown", "value"),
    Input("date-range-picker", "start_date"),
    Input("date-range-picker", "end_date"),
    Input("model-toggle", "value"),
)
def update_main_views(series_id: str, start_date: str, end_date: str, extra_models: list[str]):
    z_metrics = OVERALL_METRICS[OVERALL_METRICS["series_id"] == series_id].sort_values("mae")
    winner_row = z_metrics.iloc[0]
    winner_name = str(winner_row["model"])
    winner_col = MODEL_COLS[winner_name]

    sub = _filter_window(series_id, start_date, end_date)
    series_name = str(sub["series_name"].iloc[0])
    window_mae = float(np.mean(np.abs(sub["y"] - sub[winner_col])))

    peak_row = sub.loc[sub[winner_col].idxmax()]
    peak_label = f"{peak_row['pickup_hour']:%b %d, %H:00}"
    peak_val_txt = f"Pred: {peak_row[winner_col]:,.0f} | Actual: {peak_row['y']:,.0f}"

    fig_ts = go.Figure()
    fig_ts.add_trace(
        go.Scatter(x=sub["pickup_hour"], y=sub["y"], name="Actual Pickups", line=dict(color=MODEL_COLORS["Actual"], width=2.6))
    )
    fig_ts.add_trace(
        go.Scatter(x=sub["pickup_hour"], y=sub[winner_col], name=f"{winner_name} (Best)", line=dict(color=MODEL_COLORS[winner_name], width=2.4))
    )
    for m_name in extra_models or []:
        if m_name != winner_name and m_name in MODEL_COLS:
            dash_style = "dash" if m_name == "Prophet" else ("dot" if m_name == "Seasonal-Naive" else "solid")
            fig_ts.add_trace(
                go.Scatter(
                    x=sub["pickup_hour"],
                    y=sub[MODEL_COLS[m_name]],
                    name=m_name,
                    line=dict(color=MODEL_COLORS[m_name], width=1.9, dash=dash_style),
                )
            )

    _add_holiday_bands(fig_ts, sub)

    storm_hrs = sub[sub["is_heavy_rain_or_snow"] == 1]
    if not storm_hrs.empty:
        fig_ts.add_trace(
            go.Scatter(
                x=storm_hrs["pickup_hour"],
                y=storm_hrs["y"],
                mode="markers",
                name="Rain/Snow Shock",
                marker=dict(color="#0284c7", size=7, symbol="diamond"),
            )
        )

    fig_ts.update_layout(
        title=f"{series_name} — Hourly Taxi Pickups vs. Forecasts",
        xaxis_title="Pickup Hour (NYC Local Time)",
        yaxis_title="Pickups / Hour",
        template="plotly_white",
        hovermode="x unified",
        height=410,
        margin=dict(l=55, r=25, t=50, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )

    fig_w = go.Figure()
    fig_w.add_trace(
        go.Scatter(x=sub["pickup_hour"], y=sub["temperature_2m"], name="Temp (°C)", line=dict(color="#f59e0b", width=2))
    )
    fig_w.add_trace(
        go.Bar(x=sub["pickup_hour"], y=sub["precipitation"], name="Precip (mm)", marker_color="rgba(2, 132, 199, 0.55)", yaxis="y2")
    )
    _add_holiday_bands(fig_w, sub)

    max_precip = float(sub["precipitation"].max()) if not sub.empty else 0.0
    target_top = max(max_precip * 1.18, 0.5)
    p_dtick = 10.0
    for cand in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]:
        if target_top / cand <= 6.0:
            p_dtick = cand
            break
    p_top = float(np.ceil(target_top / p_dtick) * p_dtick)

    fig_w.update_layout(
        template="plotly_white",
        height=350,
        margin=dict(l=45, r=50, t=25, b=45),
        yaxis=dict(title="Temp (°C)"),
        yaxis2=dict(
            title="Precip (mm)",
            overlaying="y",
            side="right",
            range=[0, p_top],
            tick0=0,
            dtick=p_dtick,
            showgrid=False,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )

    mape_str = f"{winner_row['mape_pct']:.2f}%" if pd.notna(winner_row["mape_pct"]) else "N/A"
    return (
        winner_name,
        f"Day-Ahead XGB_24h MAE: {z_metrics[z_metrics['model']=='XGBoost_24h']['mae'].values[0]:,.1f}",
        f"{winner_row['mae']:,.1f}",
        f"Window MAE: {window_mae:,.1f}",
        f"{winner_row['rmse']:,.1f}",
        mape_str,
        peak_label,
        peak_val_txt,
        fig_ts,
        fig_w,
    )


@callback(
    Output("shap-subtitle", "children"),
    Output("shap-drivers-graph", "figure"),
    Input("zone-dropdown", "value"),
    Input("shap-hour-dropdown", "value"),
    Input("shap-model-radio", "value"),
)
def update_shap_panel(series_id: str, selected_iso: str, shap_horizon: str):
    """Render local SHAP drivers for the exact selected zone, hour, and horizon."""
    target_ts = pd.Timestamp(selected_iso)
    if shap_horizon == "24h":
        shap_src, feat_list, pred_col, model_lbl = SHAP_24H, FEATURES_24H, "pred_xgboost_24h", "XGBoost_24h"
    else:
        shap_src, feat_list, pred_col, model_lbl = SHAP_1H, FEATURES_1H, "pred_xgboost_1h", "XGBoost_1h"

    shap_row = shap_src[(shap_src["series_id"] == series_id) & (shap_src["pickup_hour"] == target_ts)]
    feat_row = FEAT_TEST[(FEAT_TEST["series_id"] == series_id) & (FEAT_TEST["pickup_hour"] == target_ts)]
    pred_row = TEST_DF[(TEST_DF["series_id"] == series_id) & (TEST_DF["pickup_hour"] == target_ts)]

    fig_shap = go.Figure()
    if shap_row.empty or feat_row.empty or pred_row.empty:
        return "No SHAP values available for the selected hour.", fig_shap

    s_rec = shap_row.iloc[0]
    f_rec = feat_row.iloc[0]
    p_rec = pred_row.iloc[0]
    base_val = float(s_rec["base_value"])

    contribs = pd.Series({feat: float(s_rec[f"shap_{feat}"]) for feat in feat_list})
    top_feats = contribs.reindex(contribs.abs().sort_values(ascending=False).head(10).index).iloc[::-1]

    y_labels = [format_shap_feature_label(feat, f_rec[feat]) for feat in top_feats.index]
    colors = ["#2563eb" if v >= 0 else "#ef4444" for v in top_feats.values]

    min_v = float(min(0.0, top_feats.min()))
    max_v = float(max(0.0, top_feats.max()))
    span = max(max_v - min_v, 1.0)
    x_pad_left = min_v - 0.16 * span if min_v < 0 else -0.04 * span
    x_pad_right = max_v + 0.16 * span if max_v > 0 else 0.04 * span

    fig_shap.add_trace(
        go.Bar(
            x=top_feats.values,
            y=y_labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}" for v in top_feats.values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig_shap.add_vline(x=0, line_width=1.2, line_color="#64748b")
    fig_shap.update_layout(
        xaxis_title=f"Local SHAP Contribution vs. Base Value ({base_val:,.1f} pickups/h)",
        xaxis=dict(range=[x_pad_left, x_pad_right], zeroline=True, zerolinewidth=1.2, zerolinecolor="#64748b"),
        template="plotly_white",
        height=350,
        margin=dict(l=215, r=55, t=15, b=45),
    )

    h_tag = f" | Holiday: {p_rec['holiday_name']}" if p_rec["is_holiday"] == 1 else ""
    subtitle = (
        f"{model_lbl} at {target_ts:%Y-%m-%d %H:00}{h_tag} — "
        f"Base={base_val:,.0f}, Pred={p_rec[pred_col]:,.0f}, Actual={p_rec['y']:,.0f}"
    )
    return subtitle, fig_shap


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
