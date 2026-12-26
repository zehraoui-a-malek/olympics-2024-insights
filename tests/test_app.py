"""Tests for the Gradio app callbacks and layout construction."""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import app  # noqa: E402
import viz  # noqa: E402


def test_build_app_returns_gradio_blocks():
    demo = app.build_app()
    assert isinstance(demo, gr.Blocks)


def test_update_overview_all_data():
    kpi_html, dist_fig, top_table, top_fig = app.update_overview(
        "All", "All", "All"
    )
    assert "10,944" in kpi_html
    assert "1,044" in kpi_html
    assert "Gold: <b>329</b>" in kpi_html
    assert isinstance(dist_fig, go.Figure)
    assert isinstance(top_fig, go.Figure)
    assert len(top_table) == 10
    assert top_table.iloc[0]["Country/NOC"] == "USA"
    assert int(top_table.iloc[0]["Total"]) == 126


def test_update_overview_with_shared_filters():
    kpi_html, _, top_table, _ = app.update_overview(
        "All", "All", "Gold Medal"
    )
    assert "Gold: <b>329</b>" in kpi_html
    assert "Silver: <b>0</b>" in kpi_html
    assert len(top_table) == 10
    assert int(top_table["Total"].sum()) > 0

    usa_html, _, usa_table, _ = app.update_overview("USA", "All", "All")
    assert len(usa_table) == 1
    assert int(usa_table.iloc[0]["Total"]) == 126
    assert "126" in usa_html
    assert "<div" in usa_html


def test_update_shared_filters_syncs_prediction_inputs():
    result = app.update_shared_filters("FRA", "3x3 Basketball", "All")
    assert len(result) == 8
    assert isinstance(result[0], str)
    assert isinstance(result[1], go.Figure)
    assert not result[2].empty
    assert isinstance(result[3], go.Figure)

    country_update, sport_update, event_update, event_gender_update = result[4:]
    assert country_update["value"] == "FRA"
    assert sport_update["value"] == "3x3 Basketball"
    assert event_update["choices"] == ["Men", "Women"]
    assert event_update["value"] == "Men"
    assert event_gender_update["value"] == "M"

    no_sync = app.update_shared_filters("All", "All", "All")[4:]
    assert len(no_sync) == 4
    for update in no_sync:
        assert "value" not in update


def test_event_dropdown_and_gender_inference():
    update, gender_update = app.update_event_dropdown("Swimming")
    assert "Men's 100m Freestyle" in update["choices"]
    assert update["value"] in update["choices"]
    assert gender_update["value"] == app.infer_event_gender(update["value"])

    empty, empty_gender = app.update_event_dropdown("Not A Sport")
    assert empty["choices"] == []
    assert empty["value"] is None
    assert empty_gender["value"] == "O"

    assert app.infer_event_gender("Women's 100m Freestyle") == "W"
    assert app.infer_event_gender("Men's 100m Freestyle") == "M"
    assert app.infer_event_gender("Mixed Team") == "X"
    assert app.infer_event_gender("Dressage Individual") == "O"

    sync = app.sync_event_gender("Women's 100m Freestyle")
    assert sync["value"] == "W"


def test_run_prediction_ui_valid_and_invalid():
    summary, fig, table = app.run_prediction_ui(
        "USA",
        "Swimming",
        "Men's 100m Freestyle",
        "Male",
        "M",
        False,
        24,
        185,
    )
    assert "### Prediction:" in summary
    assert "Medal probability" in summary
    assert "Conditional medal color" in summary
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert len(table) == 8
    assert list(table.columns) == viz.EXPLANATION_COLUMNS

    missing_height_summary, _, missing_height_table = app.run_prediction_ui(
        "FRA",
        "3x3 Basketball",
        "Women",
        "Female",
        "W",
        True,
        27,
        None,
    )
    assert "Prediction:" in missing_height_summary
    assert "height missing" in missing_height_summary
    assert not missing_height_table.empty

    error_summary, error_fig, error_table = app.run_prediction_ui(
        "ZZZ",
        "Swimming",
        "Men's 100m Freestyle",
        "Male",
        "M",
        False,
        24,
        185,
    )
    assert "Cannot run prediction" in error_summary
    assert "Unknown country_code" in error_summary
    assert isinstance(error_fig, go.Figure)
    assert error_table.empty
