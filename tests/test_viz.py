"""Tests for overview data preparation and Plotly visualizations."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config  # noqa: E402
import viz  # noqa: E402


@pytest.fixture(scope="module")
def prediction_table() -> pd.DataFrame:
    return viz.load_prediction_table()


@pytest.fixture(scope="module")
def medal_table() -> pd.DataFrame:
    return viz.load_medals_table()


def test_medals_table_is_one_row_per_awarded_medal(medal_table):
    assert len(medal_table) == 1044
    counts = medal_table["medal_type"].value_counts().to_dict()
    assert counts == {
        "Gold Medal": 329,
        "Silver Medal": 330,
        "Bronze Medal": 385,
    }
    assert medal_table["country_code"].nunique() == 92
    assert medal_table["sport"].nunique() == 45
    assert medal_table["sport_event"].nunique() == 329


def test_kpis_on_full_dataset(prediction_table, medal_table):
    kpis = viz.compute_kpis(prediction_table, medal_table)
    assert kpis["athletes"] == 10944
    assert kpis["countries"] == 206
    assert kpis["sports"] == 45
    assert kpis["events"] == 329
    assert kpis["medals_awarded"] == 1044
    assert kpis["medals_by_type"] == {
        "Gold Medal": 329,
        "Silver Medal": 330,
        "Bronze Medal": 385,
    }
    assert kpis["medaled_athlete_events"] == 2315


def test_filters_apply_consistently_to_both_tables(prediction_table, medal_table):
    filtered_pred = viz.filter_prediction_rows(
        prediction_table, country="USA", sport="Swimming", medal_type="Gold Medal"
    )
    filtered_medals = viz.filter_medal_rows(
        medal_table, country="USA", sport="Swimming", medal_type="Gold Medal"
    )
    assert (filtered_pred["country_code"] == "USA").all()
    assert (filtered_pred["sport"] == "Swimming").all()
    assert (filtered_pred["medal_type"] == "Gold Medal").all()
    assert len(filtered_medals) > 0
    assert (filtered_medals["country_code"] == "USA").all()
    assert (filtered_medals["sport"] == "Swimming").all()
    assert (filtered_medals["medal_type"] == "Gold Medal").all()

    kpis = viz.compute_kpis(filtered_pred, filtered_medals)
    assert kpis["athletes"] > 0
    assert kpis["medals_awarded"] == len(filtered_medals)


def test_medal_distribution_and_top_nations(medal_table):
    distribution = viz.compute_medal_distribution(medal_table)
    assert list(distribution["medal_type"]) == list(config.COLOR_CLASSES)
    assert list(distribution["count"]) == [329, 330, 385]

    top10 = viz.compute_top_nations(medal_table, top_n=10)
    assert len(top10) == 10
    assert list(top10.columns) == viz.TOP_NATIONS_COLUMNS
    assert top10.iloc[0]["Country/NOC"] == "USA"
    assert int(top10.iloc[0]["Total"]) == 126
    assert top10["Total"].is_monotonic_decreasing

    usa_only = viz.compute_top_nations(
        viz.filter_medal_rows(medal_table, country="USA")
    )
    assert len(usa_only) == 1
    assert int(usa_only.iloc[0]["Total"]) == 126

    empty = viz.compute_top_nations(
        viz.filter_medal_rows(medal_table, country="ZZZ")
    )
    assert empty.empty
    assert list(empty.columns) == viz.TOP_NATIONS_COLUMNS


def test_filter_options():
    options = viz.filter_options()
    assert options["countries"][0] == viz.ALL_FILTER
    assert "USA" in options["countries"]
    assert options["sports"][0] == viz.ALL_FILTER
    assert "Swimming" in options["sports"]
    assert options["medal_types"] == [
        viz.ALL_FILTER,
        "Gold Medal",
        "Silver Medal",
        "Bronze Medal",
    ]


def test_overview_figures_and_kpi_html(medal_table):
    distribution = viz.compute_medal_distribution(medal_table)
    dist_fig = viz.make_medal_distribution_figure(distribution)
    assert isinstance(dist_fig, go.Figure)
    assert len(dist_fig.data) == 3

    top10 = viz.compute_top_nations(medal_table)
    top_fig = viz.make_top_nations_figure(top10)
    assert isinstance(top_fig, go.Figure)
    assert len(top_fig.data) == 3

    empty_fig = viz.make_top_nations_figure(
        pd.DataFrame(columns=viz.TOP_NATIONS_COLUMNS)
    )
    assert isinstance(empty_fig, go.Figure)
    assert len(empty_fig.data) == 0

    kpis = viz.compute_kpis(viz.load_prediction_table(), medal_table)
    html = viz.render_kpi_cards(kpis)
    assert "10,944" in html
    assert "Gold: <b>329</b>" in html
    assert "Medals awarded" in html


def test_local_explanation_figure_and_summary_formatting():
    empty_fig = viz.make_local_explanation_figure(None)
    assert isinstance(empty_fig, go.Figure)

    explanation = {
        "grouped_features": [
            {
                "readable_feature": "Delegation events",
                "feature_value": 264,
                "shap_value": 0.64,
                "direction": "increases medal probability",
            },
            {
                "readable_feature": "Team event",
                "feature_value": 0,
                "shap_value": -0.68,
                "direction": "decreases medal probability",
            },
        ]
    }
    fig = viz.make_local_explanation_figure(explanation, top_n=2)
    assert len(fig.data) == 1
    assert list(fig.data[0].x) == [-0.68, 0.64]

    table = viz.format_explanation_table(explanation, top_n=2)
    assert list(table.columns) == viz.EXPLANATION_COLUMNS
    assert len(table) == 2
    assert table.iloc[0]["Feature"] == "Delegation events"

    empty_table = viz.format_explanation_table(None)
    assert empty_table.empty
    assert list(empty_table.columns) == viz.EXPLANATION_COLUMNS

    payload = {
        "input": {
            "athlete_gender": "Male",
            "age": 24.0,
            "height": 185.0,
            "height_missing": 0,
            "country_code": "USA",
            "sport": "Swimming",
            "event": "Men's 100m Freestyle",
            "event_gender": "M",
            "is_team_event": 0,
            "delegation": {
                "delegation_n_athletes": 610,
                "delegation_n_sports": 44,
                "delegation_n_events": 264,
            },
        },
        "prediction": {
            "medal_probability": 0.4556,
            "threshold": 0.685022,
            "predicted_medal": False,
            "label": "No medal",
            "confidence": 0.5444,
            "color": {
                "predicted_color": "Silver Medal",
                "probabilities": {
                    "Gold Medal": 0.3439,
                    "Silver Medal": 0.3932,
                    "Bronze Medal": 0.2629,
                },
                "confidence": 0.3932,
                "applicable_when_medal": False,
            },
        },
        "explanation": explanation,
    }
    summary = viz.format_prediction_summary(payload)
    assert "Prediction: **No medal**" in summary
    assert "45.6%" in summary
    assert "Silver Medal" in summary
    assert "pre-event features only" in summary
