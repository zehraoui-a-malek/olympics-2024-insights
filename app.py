"""Gradio application for the Paris 2024 Olympics analytics and ML project.

Person A's vertical:
- shared filters (Country/NOC, Sport, Medal Type) driving the Overview tab
- Overview & KPIs tab
- Prediction tab wired to ``src/predict.py`` and SHAP explanations

Person B's clustering/geography/profile/schedule tabs can plug into the same
shared shell. Run locally with:

    python app.py
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr

# Make `src/` importable when running `python app.py` from the repo root.
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import predict  # noqa: E402
import viz  # noqa: E402
from viz import ALL_FILTER  # noqa: E402


# ---------------------------------------------------------------------------
# Cached app resources
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_service() -> predict.PredictionService:
    return predict.get_prediction_service()


@lru_cache(maxsize=1)
def get_prediction_options() -> dict[str, Any]:
    return get_service().available_options()


def infer_event_gender(event_name: str | None) -> str:
    """Best-effort event-gender code from an event label; user can override it."""
    text = (event_name or "").lower()
    if "mixed" in text:
        return "X"
    if any(token in text for token in ("women", "female", "girls")):
        return "W"
    if any(token in text for token in ("men", "male", "boys")):
        return "M"
    return "O"


# ---------------------------------------------------------------------------
# Overview callbacks
# ---------------------------------------------------------------------------
def update_overview(country: str, sport: str, medal_type: str):
    """Rebuild Overview KPIs, medal distribution, and top-nations table/chart."""
    prediction_rows = viz.filter_prediction_rows(
        viz.load_prediction_table(), country, sport, medal_type
    )
    medal_rows = viz.filter_medal_rows(
        viz.load_medals_table(), country, sport, medal_type
    )
    kpis = viz.compute_kpis(prediction_rows, medal_rows)
    distribution = viz.compute_medal_distribution(medal_rows)
    top_nations = viz.compute_top_nations(medal_rows)
    return (
        viz.render_kpi_cards(kpis),
        viz.make_medal_distribution_figure(distribution),
        top_nations,
        viz.make_top_nations_figure(top_nations),
    )


def update_shared_filters(country: str, sport: str, medal_type: str):
    """Refresh Overview and sync specific shared choices into Prediction inputs."""
    overview_outputs = update_overview(country, sport, medal_type)

    country_update = (
        gr.update(value=country)
        if country and country != ALL_FILTER
        else gr.update()
    )
    if sport and sport != ALL_FILTER:
        events = get_prediction_options()["events_by_sport"].get(sport, [])
        first_event = events[0] if events else None
        sport_update = gr.update(value=sport)
        event_update = gr.update(choices=events, value=first_event)
        event_gender_update = gr.update(value=infer_event_gender(first_event))
    else:
        sport_update = gr.update()
        event_update = gr.update()
        event_gender_update = gr.update()
    return (
        *overview_outputs,
        country_update,
        sport_update,
        event_update,
        event_gender_update,
    )


# ---------------------------------------------------------------------------
# Prediction callbacks
# ---------------------------------------------------------------------------
def update_event_dropdown(sport: str):
    """Update event choices and inferred event-gender code for a new sport."""
    events = get_prediction_options()["events_by_sport"].get(sport, [])
    first_event = events[0] if events else None
    return (
        gr.update(choices=events, value=first_event),
        gr.update(value=infer_event_gender(first_event)),
    )


def sync_event_gender(event_name: str):
    """Auto-fill the event-gender code from the selected event label."""
    return gr.update(value=infer_event_gender(event_name))


def run_prediction_ui(
    country: str,
    sport: str,
    event: str,
    athlete_gender: str,
    event_gender: str,
    is_team_event: bool,
    age: float,
    height: float | None,
):
    """Run one prediction and return summary + SHAP chart/table for the UI."""
    inputs = {
        "country_code": country,
        "sport": sport,
        "event": event,
        "athlete_gender": athlete_gender,
        "event_gender": event_gender,
        "is_team_event": bool(is_team_event),
        "age": age,
        "height": height,
    }
    try:
        payload = get_service().predict_medal(
            inputs, include_explanation=True, top_n=8
        )
    except (ValueError, TypeError) as exc:
        return (
            f"**Cannot run prediction:** {exc}",
            viz.empty_figure("Fix the inputs to see SHAP contributions"),
            viz.format_explanation_table(None),
        )

    return (
        viz.format_prediction_summary(payload),
        viz.make_local_explanation_figure(payload["explanation"], top_n=8),
        viz.format_explanation_table(payload["explanation"], top_n=8),
    )


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------
def build_app() -> gr.Blocks:
    options = get_prediction_options()
    filter_options = viz.filter_options()

    pred_countries = options["countries"]
    pred_sports = options["sports"]
    events_by_sport = options["events_by_sport"]
    default_country = "USA" if "USA" in pred_countries else pred_countries[0]
    default_sport = "Swimming" if "Swimming" in pred_sports else pred_sports[0]
    default_events = events_by_sport.get(default_sport, [])
    default_event = (
        "Men's 100m Freestyle"
        if "Men's 100m Freestyle" in default_events
        else (default_events[0] if default_events else None)
    )
    default_gender = "Male" if "Male" in options["athlete_genders"] else options["athlete_genders"][0]
    default_event_gender = infer_event_gender(default_event)
    if default_event_gender not in options["event_genders"]:
        default_event_gender = options["event_genders"][0]

    initial_kpis, initial_dist, initial_top, initial_top_fig = update_overview(
        ALL_FILTER, ALL_FILTER, ALL_FILTER
    )

    with gr.Blocks(title="Paris 2024 Olympics Analytics & ML") as demo:
        gr.Markdown(
            "# Paris 2024 Olympics Analytics & ML\n"
            "Explore athlete-event data and predict medal outcomes using only "
            "pre-event features. Shared filters drive the Overview; selecting a "
            "specific country or sport also syncs the Prediction form."
        )

        with gr.Row():
            country_filter = gr.Dropdown(
                choices=filter_options["countries"],
                value=ALL_FILTER,
                label="Shared filter — Country / NOC",
            )
            sport_filter = gr.Dropdown(
                choices=filter_options["sports"],
                value=ALL_FILTER,
                label="Shared filter — Sport",
            )
            medal_filter = gr.Dropdown(
                choices=filter_options["medal_types"],
                value=ALL_FILTER,
                label="Shared filter — Medal type",
            )

        with gr.Tabs():
            with gr.Tab("Overview & KPIs"):
                kpi_html = gr.HTML(value=initial_kpis, label="Key indicators")
                with gr.Row():
                    distribution_plot = gr.Plot(
                        value=initial_dist, label="Medal distribution"
                    )
                    top_nations_plot = gr.Plot(
                        value=initial_top_fig, label="Top 10 nations"
                    )
                top_nations_table = gr.Dataframe(
                    value=initial_top,
                    label="Top 10 medal table (official awarded medals)",
                    interactive=False,
                    wrap=True,
                )

            with gr.Tab("Prediction"):
                gr.Markdown(
                    "Predicts the probability of winning any medal and, "
                    "conditionally, the medal color. Inputs are pre-event "
                    "athlete/event/delegation attributes only."
                )
                with gr.Row():
                    pred_country = gr.Dropdown(
                        choices=pred_countries,
                        value=default_country,
                        label="Country / NOC",
                    )
                    pred_sport = gr.Dropdown(
                        choices=pred_sports,
                        value=default_sport,
                        label="Sport",
                    )
                    pred_event = gr.Dropdown(
                        choices=default_events,
                        value=default_event,
                        label="Event",
                    )
                with gr.Row():
                    pred_gender = gr.Dropdown(
                        choices=options["athlete_genders"],
                        value=default_gender,
                        label="Athlete gender",
                    )
                    pred_event_gender = gr.Dropdown(
                        choices=options["event_genders"],
                        value=default_event_gender,
                        label="Event gender code (M / W / O / X)",
                    )
                    pred_team = gr.Checkbox(
                        value=False,
                        label="Team event",
                    )
                with gr.Row():
                    pred_age = gr.Slider(
                        minimum=12,
                        maximum=70,
                        value=24,
                        step=1,
                        label="Age at opening day (years)",
                    )
                    pred_height = gr.Number(
                        value=185,
                        label="Height (cm, optional)",
                        info="Leave empty if height is missing.",
                        precision=1,
                        minimum=100,
                        maximum=250,
                    )
                predict_button = gr.Button(
                    "Predict medal probability", variant="primary"
                )

                prediction_summary = gr.Markdown(
                    "Choose an athlete profile and click **Predict**."
                )
                with gr.Row():
                    explanation_plot = gr.Plot(
                        value=viz.empty_figure(
                            "Run a prediction to see SHAP contributions"
                        ),
                        label="Local SHAP explanation",
                    )
                    explanation_table = gr.Dataframe(
                        value=viz.format_explanation_table(None),
                        label="Grouped SHAP contributions",
                        interactive=False,
                        wrap=True,
                    )

        shared_inputs = [country_filter, sport_filter, medal_filter]
        shared_outputs = [
            kpi_html,
            distribution_plot,
            top_nations_table,
            top_nations_plot,
            pred_country,
            pred_sport,
            pred_event,
            pred_event_gender,
        ]
        for component in shared_inputs:
            component.change(
                fn=update_shared_filters,
                inputs=shared_inputs,
                outputs=shared_outputs,
            )

        pred_sport.change(
            fn=update_event_dropdown,
            inputs=pred_sport,
            outputs=[pred_event, pred_event_gender],
        )
        pred_event.change(
            fn=sync_event_gender,
            inputs=pred_event,
            outputs=pred_event_gender,
        )
        predict_button.click(
            fn=run_prediction_ui,
            inputs=[
                pred_country,
                pred_sport,
                pred_event,
                pred_gender,
                pred_event_gender,
                pred_team,
                pred_age,
                pred_height,
            ],
            outputs=[prediction_summary, explanation_plot, explanation_table],
        )

    return demo


demo = build_app()


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        theme=gr.themes.Soft(),
    )
