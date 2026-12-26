"""SHAP explainability for the Paris 2024 binary medal prediction model.

All functions operate on the model-ready feature frame (columns in
`config.PREDICTION_FEATURES`). They return human-readable feature names after
the preprocessing pipeline (so one-hot columns appear as e.g.
"Country/NOC = USA") and expose both per-column and grouped contributions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

import config
import prediction_features as pf

FEATURE_LABELS = {
    "age": "Age (years)",
    "height": "Height (cm)",
    "height_missing": "Height missing",
    "is_team_event": "Team event",
    "delegation_n_athletes": "Delegation athletes",
    "delegation_n_sports": "Delegation sports",
    "delegation_n_events": "Delegation events",
    "delegation_team_event_share": "Delegation team-event share",
    "delegation_female_share": "Delegation female share",
    "athlete_gender": "Athlete gender",
    "country_code": "Country/NOC",
    "sport": "Sport",
    "sport_event": "Sport + event",
    "event_gender": "Event gender",
}


def _split_pipeline(model):
    if not isinstance(model, Pipeline):
        raise TypeError("Expected a sklearn Pipeline with a preprocessor and classifier")
    if "preprocessor" in model.named_steps:
        preprocessor = model.named_steps["preprocessor"]
    else:
        preprocessor = model.steps[0][1]
    classifier = model.steps[-1][1]
    return preprocessor, classifier


def _build_explainer(classifier, background):
    """Use TreeExplainer for the XGBoost tree model (LinearExplainer fallback)."""
    import shap

    if hasattr(classifier, "get_booster") or any(
        token in classifier.__class__.__name__.lower()
        for token in ("xgb", "forest", "tree", "boost")
    ):
        return shap.TreeExplainer(classifier), "TreeExplainer"
    return shap.LinearExplainer(classifier, background), "LinearExplainer"


def _positive_shap_values(values) -> np.ndarray:
    """Normalize SHAP output to shape (n_samples, n_features) for class 1."""
    if isinstance(values, list):
        if len(values) == 2:
            arr = np.asarray(values[1])
        elif len(values) == 1:
            arr = np.asarray(values[0])
        else:
            raise ValueError("Expected binary SHAP output")
    else:
        arr = np.asarray(values)
    if arr.ndim == 3:
        # Some SHAP versions return (n_samples, n_features, 2) for binary.
        arr = arr[..., 1]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Unexpected SHAP value shape: {arr.shape}")
    return arr


def _base_value(explainer) -> float:
    value = explainer.expected_value
    arr = np.asarray(value)
    if arr.ndim == 0:
        return float(arr)
    if arr.size >= 2:
        return float(arr.reshape(-1)[-1])
    return float(arr.reshape(-1)[0])


def get_feature_metadata(model) -> dict:
    """Return raw, human-readable, and grouped names for transformed features."""
    preprocessor = (
        _split_pipeline(model)[0] if isinstance(model, Pipeline) else model
    )
    raw_names = [str(name) for name in preprocessor.get_feature_names_out()]
    other_numeric = [
        column
        for column in config.PREDICTION_NUMERIC_FEATURES
        if column != "height"
    ]
    cat_columns = list(config.PREDICTION_CATEGORICAL_FEATURES)

    readable = ["Height (cm)"]
    groups = ["height"]
    readable.extend(FEATURE_LABELS.get(column, column) for column in other_numeric)
    groups.extend(other_numeric)

    try:
        onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        categories = onehot.categories_
        for column, values in zip(cat_columns, categories):
            label = FEATURE_LABELS.get(column, column)
            for value in values:
                readable.append(f"{label} = {value}")
                groups.append(column)
    except Exception:  # noqa: BLE001
        readable, groups = [], []

    if len(readable) != len(raw_names):
        # Fallback: derive readable names by parsing sklearn output names.
        readable, groups = [], []
        cat_columns_sorted = sorted(cat_columns, key=len, reverse=True)
        for name in raw_names:
            if name.startswith("height__"):
                readable.append("Height (cm)")
                groups.append("height")
            elif name.startswith("num__"):
                column = name.split("__", 1)[1]
                readable.append(FEATURE_LABELS.get(column, column))
                groups.append(column)
            elif name.startswith("cat__"):
                remainder = name.split("__", 1)[1]
                matched = False
                for column in cat_columns_sorted:
                    if remainder.startswith(column + "_"):
                        value = remainder[len(column) + 1 :]
                        label = FEATURE_LABELS.get(column, column)
                        readable.append(f"{label} = {value}")
                        groups.append(column)
                        matched = True
                        break
                if not matched:
                    readable.append(remainder)
                    groups.append("other")
            else:
                readable.append(name)
                groups.append("other")

    return {
        "feature_names": raw_names,
        "readable_names": readable,
        "feature_groups": groups,
        "n_features": len(raw_names),
    }


def _normalize_feature_frame(X: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame with model feature columns")
    missing = [column for column in config.PREDICTION_FEATURES if column not in X.columns]
    if missing:
        raise ValueError(f"Feature frame is missing columns: {missing}")
    return X[config.PREDICTION_FEATURES].copy()


def global_explanation(
    model,
    X_features: pd.DataFrame,
    max_samples: int = 1000,
    random_state: int = config.RANDOM_SEED,
) -> dict:
    """Compute global mean absolute SHAP importance on a feature frame sample."""
    X = _normalize_feature_frame(X_features)
    if len(X) == 0:
        raise ValueError("Cannot explain an empty dataset")
    if len(X) > max_samples:
        X = X.sample(n=max_samples, random_state=random_state)
    X = X.reset_index(drop=True)

    preprocessor, classifier = _split_pipeline(model)
    metadata = get_feature_metadata(preprocessor)
    X_transformed = preprocessor.transform(X)
    explainer, explainer_name = _build_explainer(classifier, X_transformed)
    shap_values = _positive_shap_values(explainer.shap_values(X_transformed))
    if shap_values.shape[1] != metadata["n_features"]:
        raise ValueError(
            f"SHAP feature count {shap_values.shape[1]} != "
            f"preprocessor feature count {metadata['n_features']}"
        )

    table = pd.DataFrame(
        {
            "feature": metadata["feature_names"],
            "readable_feature": metadata["readable_names"],
            "feature_group": metadata["feature_groups"],
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            "mean_shap": shap_values.mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)

    grouped_table = (
        table.groupby("feature_group", as_index=False)
        .agg(
            readable_feature=("readable_feature", "first"),
            mean_abs_shap=("mean_abs_shap", "sum"),
            mean_shap=("mean_shap", "sum"),
            n_columns=("feature", "size"),
        )
        .sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    )
    grouped_table["readable_feature"] = grouped_table["feature_group"].map(
        lambda group: FEATURE_LABELS.get(group, group)
    )

    return {
        "table": table,
        "grouped_table": grouped_table,
        "base_value": _base_value(explainer),
        "n_samples": int(len(X)),
        "n_features": int(metadata["n_features"]),
        "feature_names": metadata["feature_names"],
        "readable_names": metadata["readable_names"],
        "feature_groups": metadata["feature_groups"],
        "explainer": explainer_name,
    }


def local_explanation(
    model,
    x_features: pd.DataFrame,
    top_n: int = 10,
) -> dict:
    """Explain one prediction with SHAP values, names, values and directions."""
    X = _normalize_feature_frame(x_features)
    if len(X) != 1:
        raise ValueError("local_explanation expects exactly one row")
    X = X.reset_index(drop=True)

    preprocessor, classifier = _split_pipeline(model)
    metadata = get_feature_metadata(preprocessor)
    X_transformed = preprocessor.transform(X)
    explainer, explainer_name = _build_explainer(classifier, X_transformed)
    shap_row = _positive_shap_values(explainer.shap_values(X_transformed))[0]
    if len(shap_row) != metadata["n_features"]:
        raise ValueError(
            f"SHAP feature count {len(shap_row)} != "
            f"preprocessor feature count {metadata['n_features']}"
        )

    source_row = X.iloc[0]

    def _clean_value(value):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        if pd.isna(value):
            return None
        return value

    records = []
    for idx, (raw_name, readable, group) in enumerate(
        zip(
            metadata["feature_names"],
            metadata["readable_names"],
            metadata["feature_groups"],
        )
    ):
        value = _clean_value(source_row[group]) if group in source_row.index else None
        contribution = float(shap_row[idx])
        records.append(
            {
                "feature": raw_name,
                "readable_feature": readable,
                "feature_group": group,
                "feature_value": value,
                "shap_value": contribution,
                "abs_shap": abs(contribution),
                "direction": "increases medal probability"
                if contribution >= 0
                else "decreases medal probability",
                "active": bool(
                    group not in config.PREDICTION_CATEGORICAL_FEATURES
                    or X_transformed[0, idx] != 0
                ),
            }
        )

    records.sort(key=lambda item: item["abs_shap"], reverse=True)

    grouped = {}
    for record in records:
        group = record["feature_group"]
        grouped.setdefault(group, 0.0)
        grouped[group] += record["shap_value"]
    grouped_records = [
        {
            "feature_group": group,
            "readable_feature": FEATURE_LABELS.get(group, group),
            "feature_value": _clean_value(source_row[group])
            if group in source_row.index
            else None,
            "shap_value": value,
            "abs_shap": abs(value),
            "direction": "increases medal probability"
            if value >= 0
            else "decreases medal probability",
        }
        for group, value in grouped.items()
    ]
    grouped_records.sort(key=lambda item: item["abs_shap"], reverse=True)

    return {
        "base_value": _base_value(explainer),
        "n_features": int(metadata["n_features"]),
        "explainer": explainer_name,
        "top_features": records[:top_n],
        "grouped_features": grouped_records[:top_n],
    }


def plot_global_bar(global_result: dict, top_n: int = 20):
    """Horizontal bar chart of the top global mean |SHAP| features."""
    import matplotlib.pyplot as plt

    table = global_result["table"].head(top_n).iloc[::-1]
    height = max(4.0, 0.34 * len(table))
    fig, ax = plt.subplots(figsize=(9, height))
    ax.barh(table["readable_feature"], table["mean_abs_shap"], color="#4C72B0")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Global SHAP importance (top {len(table)} features)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_local_bar(local_result: dict, top_n: int = 10):
    """Horizontal bar chart of one prediction's top SHAP contributions."""
    import matplotlib.pyplot as plt

    records = local_result["top_features"][:top_n][::-1]
    labels = [record["readable_feature"] for record in records]
    values = [record["shap_value"] for record in records]
    colors = ["#C44E52" if value >= 0 else "#4C72B0" for value in values]
    height = max(3.5, 0.42 * len(records))
    fig, ax = plt.subplots(figsize=(9, height))
    ax.barh(labels, values, color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP contribution to medal probability")
    ax.set_title("Local SHAP explanation (top features)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig
