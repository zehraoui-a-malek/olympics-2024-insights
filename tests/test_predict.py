"""Tests for the medal prediction inference wrapper."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config  # noqa: E402
import predict  # noqa: E402

BASE_INPUT = {
    "athlete_gender": "Male",
    "age": 24,
    "height": 185,
    "country_code": "USA",
    "sport": "Swimming",
    "event": "Men's 100m Freestyle",
    "event_gender": "M",
    "is_team_event": 0,
}


@pytest.fixture(scope="module")
def service() -> predict.PredictionService:
    return predict.PredictionService()


def test_service_loads_artifacts_and_options(service):
    assert service.threshold == pytest.approx(0.685022, abs=1e-6)
    assert service.feature_columns == list(config.PREDICTION_FEATURES)
    assert service.color_classes == list(config.COLOR_CLASSES)

    options = service.available_options()
    assert "USA" in options["countries"]
    assert "Swimming" in options["sports"]
    assert "Men's 100m Freestyle" in options["events_by_sport"]["Swimming"]
    assert set(options["event_genders"]) == {"M", "O", "W", "X"}
    assert set(options["athlete_genders"]) == {"Female", "Male"}

    delegation = service.get_delegation_profile("USA")
    assert set(delegation) == set(config.PREDICTION_DELEGATION_FEATURES)
    assert all(np.isfinite(value) for value in delegation.values())


def test_predict_medal_payload(service):
    payload = service.predict_medal(BASE_INPUT, top_n=8)

    assert payload["input"]["athlete_gender"] == "Male"
    assert payload["input"]["age"] == pytest.approx(24.0, abs=1e-6)
    assert payload["input"]["height"] == pytest.approx(185.0)
    assert payload["input"]["height_missing"] == 0
    assert payload["input"]["country_code"] == "USA"
    assert set(payload["input"]["delegation"]) == set(
        config.PREDICTION_DELEGATION_FEATURES
    )

    prediction = payload["prediction"]
    probability = prediction["medal_probability"]
    assert 0.0 <= probability <= 1.0
    assert prediction["threshold"] == pytest.approx(service.threshold)
    assert prediction["predicted_medal"] is (probability >= service.threshold)
    assert prediction["label"] == (
        "Medal" if prediction["predicted_medal"] else "No medal"
    )
    assert prediction["confidence"] == pytest.approx(
        max(probability, 1.0 - probability)
    )

    color = prediction["color"]
    assert list(color["probabilities"]) == list(config.COLOR_CLASSES)
    assert sum(color["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert color["predicted_color"] == max(
        color["probabilities"], key=color["probabilities"].get
    )
    assert color["confidence"] == pytest.approx(
        max(color["probabilities"].values())
    )
    assert color["applicable_when_medal"] is prediction["predicted_medal"]

    explanation = payload["explanation"]
    assert explanation["explainer"] == "TreeExplainer"
    assert explanation["n_features"] == 591
    assert np.isfinite(explanation["base_value"])
    assert len(explanation["top_features"]) == 8
    for record in explanation["top_features"]:
        assert np.isfinite(record["shap_value"])
        assert record["readable_feature"]
        assert not record["readable_feature"].startswith(("num__", "cat__", "height__"))
    assert explanation["grouped_features"]
    assert all(
        np.isfinite(record["shap_value"])
        for record in explanation["grouped_features"]
    )

    roundtrip = json.loads(json.dumps(payload, allow_nan=False))
    assert roundtrip == payload


def test_missing_height_is_imputed(service):
    inputs = {**BASE_INPUT, "height": None}
    payload = service.predict_medal(inputs, top_n=5)

    assert payload["input"]["height"] is None
    assert payload["input"]["height_missing"] == 1
    assert 0.0 <= payload["prediction"]["medal_probability"] <= 1.0
    assert all(
        np.isfinite(record["shap_value"])
        for record in payload["explanation"]["top_features"]
    )
    json.dumps(payload, allow_nan=False)


def test_birth_date_input_and_normalization(service):
    inputs = {
        **BASE_INPUT,
        "athlete_gender": "male",
        "country_code": "usa",
        "event_gender": "m",
        "birth_date": "1998-01-01",
        "is_team_event": "false",
    }
    inputs.pop("age")
    payload = service.predict_medal(inputs, include_explanation=False)

    assert payload["input"]["athlete_gender"] == "Male"
    assert payload["input"]["country_code"] == "USA"
    assert payload["input"]["event_gender"] == "M"
    assert payload["input"]["is_team_event"] == 0
    assert payload["input"]["age"] == pytest.approx(26.57, abs=0.02)
    assert payload["explanation"] is None


def test_extra_target_fields_are_ignored(service):
    base = service.predict_medal(BASE_INPUT, top_n=5)
    with_targets = service.predict_medal(
        {
            **BASE_INPUT,
            "medaled": 1,
            "medal_type": "Gold Medal",
            "rank": 1,
            "score": 100,
        },
        top_n=5,
    )
    assert with_targets == base


def test_pandas_series_input_matches_dict(service):
    from_dict = service.predict_medal(BASE_INPUT, include_explanation=False)
    from_series = service.predict_medal(
        pd.Series(BASE_INPUT), include_explanation=False
    )
    assert from_series == from_dict


def test_predict_batch_matches_single(service):
    rows = [
        BASE_INPUT,
        {**BASE_INPUT, "height": None},
        {
            **BASE_INPUT,
            "athlete_gender": "Female",
            "age": 27,
            "height": 170,
            "country_code": "FRA",
            "sport": "3x3 Basketball",
            "event": "Women",
            "event_gender": "W",
            "is_team_event": 1,
        },
    ]
    batch = service.predict_batch(rows)
    assert len(batch) == 3

    singles = [
        service.predict_medal(row, include_explanation=False)["prediction"]
        for row in rows
    ]
    expected_probs = [item["medal_probability"] for item in singles]
    assert np.allclose(batch["medal_probability"], expected_probs)
    assert list(batch["predicted_medal"]) == [
        item["predicted_medal"] for item in singles
    ]
    assert list(batch["predicted_label"]) == [item["label"] for item in singles]
    for index, item in enumerate(singles):
        color = item["color"]
        assert batch.loc[index, "color_gold_probability"] == pytest.approx(
            color["probabilities"]["Gold Medal"]
        )
        assert batch.loc[index, "color_silver_probability"] == pytest.approx(
            color["probabilities"]["Silver Medal"]
        )
        assert batch.loc[index, "color_bronze_probability"] == pytest.approx(
            color["probabilities"]["Bronze Medal"]
        )
        assert batch.loc[index, "predicted_color"] == color["predicted_color"]

    empty = service.predict_batch([])
    assert empty.empty
    assert "medal_probability" in empty.columns


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"country_code": "ZZZ"}, "Unknown country_code"),
        ({"sport": "Quidditch"}, "Unknown sport"),
        ({"event": "Not An Event"}, "Unknown event"),
        ({"athlete_gender": "Unknown"}, "Unknown athlete_gender"),
        ({"event_gender": "Z"}, "Unknown event_gender"),
        ({"age": 5}, "'age' must be between"),
        ({"age": "abc"}, "'age' must be numeric"),
        ({"height": 20}, "'height' must be in centimetres"),
        ({"is_team_event": "maybe"}, "'is_team_event' must be 0/1"),
    ],
)
def test_predict_validation_errors(service, overrides, message):
    with pytest.raises(ValueError, match=message):
        service.predict_medal({**BASE_INPUT, **overrides})


def test_missing_required_fields(service):
    for field in ("country_code", "sport", "event", "athlete_gender", "event_gender"):
        inputs = dict(BASE_INPUT)
        inputs.pop(field)
        with pytest.raises(ValueError, match=f"Missing required input field: '{field}'"):
            service.predict_medal(inputs)

    no_age = {key: value for key, value in BASE_INPUT.items() if key != "age"}
    with pytest.raises(ValueError, match="Provide 'age' or 'birth_date'"):
        service.predict_medal(no_age)

    bad_birth_date = {**no_age, "birth_date": "not-a-date"}
    with pytest.raises(ValueError, match="could not be parsed"):
        service.predict_medal(bad_birth_date)


def test_predict_input_type_and_batch_row_errors(service):
    with pytest.raises(TypeError, match="must be a mapping"):
        service.predict_medal([BASE_INPUT])

    with pytest.raises(ValueError, match="Row 1: Unknown country_code"):
        service.predict_batch([BASE_INPUT, {**BASE_INPUT, "country_code": "ZZZ"}])
