"""Smoke tests for SHAP explainability utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config  # noqa: E402
import explainability as ex  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return joblib.load(config.MODEL_PATH)


@pytest.fixture(scope="module")
def sample_features(model):
    """Create model-compatible synthetic rows without needing the raw parquet."""
    preprocessor = model.named_steps["preprocessor"]
    onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    rng = np.random.default_rng(config.RANDOM_SEED)
    n_rows = 24
    data = {
        "age": rng.uniform(18, 38, n_rows).round(1),
        "height": rng.normal(175, 9, n_rows).round(1),
        "height_missing": rng.integers(0, 2, n_rows),
        "is_team_event": rng.integers(0, 2, n_rows),
        "delegation_n_athletes": rng.integers(5, 600, n_rows),
        "delegation_n_sports": rng.integers(2, 40, n_rows),
        "delegation_n_events": rng.integers(3, 200, n_rows),
        "delegation_team_event_share": rng.uniform(0, 0.6, n_rows).round(2),
        "delegation_female_share": rng.uniform(0, 0.7, n_rows).round(2),
    }
    for column, categories in zip(
        config.PREDICTION_CATEGORICAL_FEATURES, onehot.categories_
    ):
        data[column] = rng.choice(np.asarray(categories, dtype=object), size=n_rows)
    return pd.DataFrame(data)[list(config.PREDICTION_FEATURES)]


def test_get_feature_metadata(model, sample_features):
    preprocessor = model.named_steps["preprocessor"]
    transformed_width = preprocessor.transform(sample_features).shape[1]
    metadata = ex.get_feature_metadata(preprocessor)

    assert metadata["n_features"] == transformed_width
    assert len(metadata["feature_names"]) == transformed_width
    assert len(metadata["readable_names"]) == transformed_width
    assert len(metadata["feature_groups"]) == transformed_width
    assert all(metadata["readable_names"])
    assert not any(
        name.startswith(("num__", "cat__", "height__"))
        for name in metadata["readable_names"]
    )
    assert "Age (years)" in metadata["readable_names"]
    assert any(name.startswith("Sport = ") for name in metadata["readable_names"])


def test_global_explanation(model, sample_features):
    result = ex.global_explanation(model, sample_features, max_samples=10)

    assert result["explainer"] == "TreeExplainer"
    assert result["n_samples"] == 10
    assert result["n_features"] == len(result["table"])
    assert np.isfinite(result["base_value"])
    assert np.isfinite(result["table"]["mean_abs_shap"]).all()
    assert (result["table"]["mean_abs_shap"] >= 0).all()
    assert result["table"]["mean_abs_shap"].is_monotonic_decreasing

    grouped = result["grouped_table"]
    assert len(grouped) == result["table"]["feature_group"].nunique()
    assert np.isfinite(grouped["mean_abs_shap"]).all()
    assert np.isclose(
        grouped["mean_abs_shap"].sum(), result["table"]["mean_abs_shap"].sum()
    )


def test_local_explanation(model, sample_features):
    row = sample_features.iloc[[0]]
    result = ex.local_explanation(model, row, top_n=1000)

    assert result["explainer"] == "TreeExplainer"
    assert np.isfinite(result["base_value"])
    assert result["n_features"] == len(result["top_features"])
    assert all(np.isfinite(r["shap_value"]) for r in result["top_features"])
    assert all(isinstance(r["active"], bool) for r in result["top_features"])
    assert {
        r["direction"] for r in result["top_features"]
    } <= {"increases medal probability", "decreases medal probability"}
    assert all("feature_value" in r for r in result["grouped_features"])
    assert np.isclose(
        sum(r["shap_value"] for r in result["top_features"]),
        sum(r["shap_value"] for r in result["grouped_features"]),
        atol=1e-4,
    )


def test_local_explanation_validation(model, sample_features):
    with pytest.raises(ValueError, match="exactly one row"):
        ex.local_explanation(model, sample_features.head(2))
    with pytest.raises(ValueError, match="missing columns"):
        ex.local_explanation(model, sample_features[["age"]])


def test_plots(model, sample_features):
    global_result = ex.global_explanation(model, sample_features, max_samples=10)
    global_fig = ex.plot_global_bar(global_result, top_n=5)
    assert len(global_fig.axes[0].patches) == 5

    local_result = ex.local_explanation(model, sample_features.iloc[[0]], top_n=6)
    local_fig = ex.plot_local_bar(local_result, top_n=6)
    assert len(local_fig.axes[0].patches) == 6
