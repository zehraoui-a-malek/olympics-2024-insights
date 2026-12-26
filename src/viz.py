"""Data preparation and Plotly visualizations for the Gradio app.

Overview data comes from two places:
- ``data/processed/prediction_base.parquet`` for athlete/event/delegation KPIs.
- raw ``medals.csv`` (one row per awarded medal) for accurate medal counts,
  avoiding team-roster duplication in the athlete-level prediction table.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config
import data_pipeline

ALL_FILTER = "All"

MEDAL_COLORS = {
    "Gold Medal": "#D4AF37",
    "Silver Medal": "#A8A9AF",
    "Bronze Medal": "#CD7F32",
}

TOP_NATIONS_COLUMNS = [
    "Country/NOC",
    "Country",
    "Gold",
    "Silver",
    "Bronze",
    "Total",
]

EXPLANATION_COLUMNS = ["Feature", "Value", "SHAP contribution", "Direction"]


# ---------------------------------------------------------------------------
# Data loading and filtering
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_prediction_table() -> pd.DataFrame:
    """Load the cached athlete-event prediction table with a sport_event key."""
    df = data_pipeline.load_prediction_data().copy()
    df["country_code"] = df["country_code"].astype(str).str.strip()
    df["sport"] = df["sport"].astype(str)
    df["event"] = df["event"].astype(str)
    df["sport_event"] = df["sport"] + " | " + df["event"]
    return df


@lru_cache(maxsize=1)
def load_medals_table() -> pd.DataFrame:
    """Load one-row-per-awarded-medal data, with a prediction-table fallback."""
    required = ["medal_type", "discipline", "event", "country_code", "country"]
    raw_path = Path(config.RAW_MEDALS_PATH)
    if raw_path.exists():
        df = pd.read_csv(
            raw_path,
            usecols=lambda column: column in set(required) | {"code"},
        )
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise ValueError(f"{raw_path} is missing required columns: {missing}")
        df = df.rename(columns={"discipline": "sport"})
    else:
        # Fallback when raw CSV data is unavailable: approximate from the
        # cached table by collapsing duplicate team-roster rows.
        pred = load_prediction_table()
        medaled = pred.loc[pred["medal_type"].notna()]
        df = (
            medaled[["medal_type", "sport", "event", "country_code", "country"]]
            .drop_duplicates()
            .copy()
        )

    df["country_code"] = df["country_code"].astype(str).str.strip()
    df["country"] = df["country"].astype(str)
    df["sport"] = df["sport"].astype(str)
    df["event"] = df["event"].astype(str)
    df["sport_event"] = df["sport"] + " | " + df["event"]
    return df.reset_index(drop=True)


def filter_options() -> dict[str, list[str]]:
    """Shared filter choices: All + sorted values from the data."""
    pred = load_prediction_table()
    medals = load_medals_table()
    countries = sorted(
        set(pred["country_code"].dropna()) | set(medals["country_code"].dropna())
    )
    sports = sorted(set(pred["sport"].dropna()) | set(medals["sport"].dropna()))
    return {
        "countries": [ALL_FILTER, *countries],
        "sports": [ALL_FILTER, *sports],
        "medal_types": [ALL_FILTER, *config.COLOR_CLASSES],
    }


def _filter_rows(
    df: pd.DataFrame,
    country: str | None,
    sport: str | None,
    medal_type: str | None,
) -> pd.DataFrame:
    out = df
    if country and country != ALL_FILTER:
        out = out[out["country_code"].astype(str) == str(country)]
    if sport and sport != ALL_FILTER:
        out = out[out["sport"].astype(str) == str(sport)]
    if medal_type and medal_type != ALL_FILTER and "medal_type" in out.columns:
        out = out[out["medal_type"] == medal_type]
    return out


def filter_prediction_rows(
    df: pd.DataFrame,
    country: str | None = ALL_FILTER,
    sport: str | None = ALL_FILTER,
    medal_type: str | None = ALL_FILTER,
) -> pd.DataFrame:
    """Apply shared Country / Sport / Medal Type filters to athlete-event rows."""
    return _filter_rows(df, country, sport, medal_type)


def filter_medal_rows(
    df: pd.DataFrame,
    country: str | None = ALL_FILTER,
    sport: str | None = ALL_FILTER,
    medal_type: str | None = ALL_FILTER,
) -> pd.DataFrame:
    """Apply shared filters to the official awarded-medal table."""
    return _filter_rows(df, country, sport, medal_type)


# ---------------------------------------------------------------------------
# Overview computations
# ---------------------------------------------------------------------------
def compute_kpis(
    prediction_rows: pd.DataFrame, medal_rows: pd.DataFrame
) -> dict[str, Any]:
    """Compute overview KPIs from the filtered athlete-event and medal tables."""
    type_counts = {
        label: int((medal_rows["medal_type"] == label).sum())
        for label in config.COLOR_CLASSES
    }
    return {
        "athletes": int(prediction_rows["athlete_code"].nunique()),
        "countries": int(prediction_rows["country_code"].nunique()),
        "sports": int(prediction_rows["sport"].nunique()),
        "events": int(prediction_rows["sport_event"].nunique()),
        "medals_awarded": int(len(medal_rows)),
        "medals_by_type": type_counts,
        "medaled_athlete_events": int(
            prediction_rows["medaled"].sum()
            if "medaled" in prediction_rows.columns
            else 0
        ),
    }


def compute_medal_distribution(medal_rows: pd.DataFrame) -> pd.DataFrame:
    """Count awarded medals by color (Gold / Silver / Bronze)."""
    counts = (
        medal_rows["medal_type"]
        .value_counts()
        .reindex(config.COLOR_CLASSES, fill_value=0)
    )
    return pd.DataFrame(
        {"medal_type": list(counts.index), "count": counts.to_numpy(dtype=int)}
    )


def compute_top_nations(
    medal_rows: pd.DataFrame, top_n: int = 10
) -> pd.DataFrame:
    """Rank countries by official medals, breaking ties by gold/silver/bronze."""
    if medal_rows.empty:
        return pd.DataFrame(columns=TOP_NATIONS_COLUMNS)

    counts = (
        medal_rows.groupby(
            ["country_code", "country", "medal_type"], observed=True
        )
        .size()
        .unstack("medal_type", fill_value=0)
    )
    for medal_type in config.COLOR_CLASSES:
        if medal_type not in counts.columns:
            counts[medal_type] = 0
    counts = counts[list(config.COLOR_CLASSES)]
    counts["Total"] = counts.sum(axis=1)

    counts = (
        counts.reset_index()
        .sort_values(
            ["Total", *config.COLOR_CLASSES],
            ascending=[False, False, False, False],
            kind="stable",
        )
        .head(top_n)
        .rename(
            columns={
                "country_code": "Country/NOC",
                "country": "Country",
                "Gold Medal": "Gold",
                "Silver Medal": "Silver",
                "Bronze Medal": "Bronze",
            }
        )
    )
    return counts[TOP_NATIONS_COLUMNS].reset_index(drop=True)


def render_kpi_cards(kpis: dict[str, Any]) -> str:
    """Render KPI cards as lightweight HTML for the Overview tab."""
    cards = [
        ("Athletes", f"{kpis['athletes']:,}"),
        ("Countries / NOCs", f"{kpis['countries']:,}"),
        ("Sports", f"{kpis['sports']:,}"),
        ("Events", f"{kpis['events']:,}"),
        ("Medals awarded", f"{kpis['medals_awarded']:,}"),
    ]
    card_html = "".join(
        (
            "<div style='flex:1; min-width:130px; padding:14px 16px; "
            "border-radius:10px; background:#f5f7fb; "
            "border:1px solid #e1e6f0;'>"
            "<div style='font-size:12px; color:#5b6475; text-transform:uppercase; "
            f"letter-spacing:0.04em;'>{label}</div>"
            "<div style='font-size:26px; font-weight:700; color:#1f2937; "
            f"margin-top:4px;'>{value}</div>"
            "</div>"
        )
        for label, value in cards
    )
    medals = kpis["medals_by_type"]
    breakdown = (
        f"<div style='margin-top:10px; color:#5b6475; font-size:13px;'>"
        f"Gold: <b>{medals['Gold Medal']:,}</b> &nbsp;|&nbsp; "
        f"Silver: <b>{medals['Silver Medal']:,}</b> &nbsp;|&nbsp; "
        f"Bronze: <b>{medals['Bronze Medal']:,}</b> &nbsp;|&nbsp; "
        f"Medaled athlete-events: <b>{kpis['medaled_athlete_events']:,}</b>"
        "</div>"
    )
    return (
        "<div style='display:flex; gap:12px; flex-wrap:wrap; margin:4px 0;'>"
        f"{card_html}</div>{breakdown}"
    )


# ---------------------------------------------------------------------------
# Plotly figures
# ---------------------------------------------------------------------------
def empty_figure(message: str = "No data matches the current filters") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 14, "color": "#6b7280"},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=300, margin={"l": 20, "r": 20, "t": 30, "b": 20})
    return fig


def make_medal_distribution_figure(distribution: pd.DataFrame) -> go.Figure:
    """Bar chart of awarded medals by color."""
    if distribution.empty or distribution["count"].sum() == 0:
        return empty_figure("No medals match the current filters")
    fig = px.bar(
        distribution,
        x="medal_type",
        y="count",
        color="medal_type",
        color_discrete_map=MEDAL_COLORS,
        text="count",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        title="Medal distribution",
        xaxis_title=None,
        yaxis_title="Medals awarded",
        showlegend=False,
        height=360,
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
    )
    return fig


def make_top_nations_figure(top_nations: pd.DataFrame) -> go.Figure:
    """Horizontal stacked bar chart of the top medal-winning nations."""
    if top_nations.empty:
        return empty_figure("No medal records match the current filters")
    plot_df = top_nations.sort_values("Total", ascending=True)
    fig = go.Figure()
    for medal_type, column, color in [
        ("Gold Medal", "Gold", MEDAL_COLORS["Gold Medal"]),
        ("Silver Medal", "Silver", MEDAL_COLORS["Silver Medal"]),
        ("Bronze Medal", "Bronze", MEDAL_COLORS["Bronze Medal"]),
    ]:
        fig.add_bar(
            y=plot_df["Country/NOC"],
            x=plot_df[column],
            name=medal_type,
            orientation="h",
            marker_color=color,
            hovertemplate=(
                f"%{{y}}<br>{medal_type}: %{{x}}<extra></extra>"
            ),
        )
    fig.update_layout(
        title="Top medal-winning nations",
        barmode="stack",
        xaxis_title="Medals",
        yaxis_title=None,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        height=max(340, 34 * len(plot_df) + 110),
        margin={"l": 70, "r": 30, "t": 80, "b": 40},
    )
    return fig


def make_local_explanation_figure(
    explanation: dict[str, Any] | None, top_n: int = 8
) -> go.Figure:
    """Horizontal bar chart of grouped SHAP contributions for one prediction."""
    if not explanation:
        return empty_figure("Run a prediction to see SHAP contributions")
    records = list(explanation.get("grouped_features", []))[:top_n]
    if not records:
        return empty_figure("No SHAP contributions available")
    records = list(reversed(records))

    labels = [record["readable_feature"] for record in records]
    values = [float(record["shap_value"]) for record in records]
    source_values = [
        _format_value(record.get("feature_value")) for record in records
    ]
    colors = ["#C44E52" if value >= 0 else "#4C72B0" for value in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            customdata=list(zip(source_values, values)),
            hovertemplate=(
                "%{y}<br>Input value: %{customdata[0]}"
                "<br>SHAP contribution: %{x:+.4f}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0.0, line_width=1, line_color="#374151")
    fig.update_layout(
        title="Top SHAP contributions — binary medal model",
        xaxis_title="SHAP contribution (positive = higher medal likelihood)",
        yaxis_title=None,
        height=max(320, 38 * len(records) + 110),
        margin={"l": 160, "r": 30, "t": 60, "b": 45},
    )
    return fig


# ---------------------------------------------------------------------------
# Formatting for the Prediction tab
# ---------------------------------------------------------------------------
def _format_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "—"
        return f"{float(value):.2f}".rstrip("0").rstrip(".")
    if isinstance(value, (np.integer,)):
        return str(int(value))
    return str(value)


def format_prediction_summary(payload: dict[str, Any]) -> str:
    """Format the predict.py payload as a concise Markdown summary."""
    inputs = payload["input"]
    prediction = payload["prediction"]
    color = prediction["color"]
    probability = prediction["medal_probability"]
    color_text = " | ".join(
        f"{label}: {prob * 100:.1f}%"
        for label, prob in color["probabilities"].items()
    )
    height_text = (
        "missing (imputed from sport/gender median)"
        if inputs["height_missing"]
        else f"{inputs['height']:.0f} cm"
    )
    return "\n".join(
        [
            f"### Prediction: **{prediction['label']}**",
            "",
            f"- **Athlete profile:** {inputs['athlete_gender']}, "
            f"age {inputs['age']:.1f}, height {height_text}, "
            f"**{inputs['country_code']}** — {inputs['sport']} / {inputs['event']}",
            f"- **Medal probability:** **{probability * 100:.1f}%** "
            f"(decision threshold: {prediction['threshold'] * 100:.1f}%)",
            f"- **Decision confidence:** {prediction['confidence'] * 100:.1f}%",
            f"- **Conditional medal color (if medaled):** "
            f"**{color['predicted_color']}** — {color_text}",
            f"- **Pre-event delegation profile:** "
            f"{int(inputs['delegation']['delegation_n_athletes'])} athletes, "
            f"{int(inputs['delegation']['delegation_n_sports'])} sports, "
            f"{int(inputs['delegation']['delegation_n_events'])} events",
            "",
            "> Uses pre-event features only; predictions are statistical "
            "associations, not causal forecasts or team-selection advice.",
        ]
    )


def format_explanation_table(
    explanation: dict[str, Any] | None, top_n: int = 8
) -> pd.DataFrame:
    """Convert grouped SHAP contributions into a display DataFrame."""
    if not explanation:
        return pd.DataFrame(columns=EXPLANATION_COLUMNS)
    records = list(explanation.get("grouped_features", []))[:top_n]
    rows = [
        {
            "Feature": record["readable_feature"],
            "Value": _format_value(record.get("feature_value")),
            "SHAP contribution": round(float(record["shap_value"]), 4),
            "Direction": record["direction"],
        }
        for record in records
    ]
    return pd.DataFrame(rows, columns=EXPLANATION_COLUMNS)
