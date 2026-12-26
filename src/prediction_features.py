"""Feature engineering for the Paris 2024 medal prediction model.

All features are known before competition:

    athlete: athlete_gender, age at opening day, height (+ missing indicator)
    event:   sport, event, sport_event, event_gender, is_team_event
    country: country_code and pre-event delegation aggregates computed from
             roster/participation rows only (no medal or result columns)

Explicitly excluded from model features:
    medaled, medal_type, medal_code/medal_date, athlete_code, athlete_name,
    result/rank/score/time/stage/start_order fields, and any country medal
    totals or target-derived aggregates. Weight is excluded from the feature
    set because 97.67% of rows are missing and it is only populated for
    Rugby Sevens.

Missing-value policy:
    - drop rows missing birth_date or athlete_gender (14 rows, <0.1%)
    - impute height with the training median for the athlete's sport + gender
      group (global median fallback) and keep `height_missing`
    - numeric/categorical imputation is fit inside the sklearn pipeline, so it
      is learned from training data only and reused unchanged at inference
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

LEAKAGE_TOKENS = (
    "medal",
    "result",
    "rank",
    "score",
    "stage",
    "status",
    "start_order",
    "gold",
    "silver",
    "bronze",
    "medallist",
)


# ---------------------------------------------------------------------------
# Contract / validation
# ---------------------------------------------------------------------------
def assert_no_leakage(feature_columns=None) -> None:
    """Raise if any feature column is a target, ID, post-event, or excluded field."""
    columns = list(config.PREDICTION_FEATURES if feature_columns is None else feature_columns)
    forbidden_exact = set(config.PREDICTION_FORBIDDEN_FEATURE_COLUMNS) | set(
        config.PREDICTION_EXCLUDED_FEATURES
    )
    problems = []
    for column in columns:
        lowered = str(column).lower()
        if column in forbidden_exact:
            problems.append(column)
        elif any(token in lowered for token in LEAKAGE_TOKENS):
            problems.append(column)
    if problems:
        raise ValueError(f"Forbidden/leakage-prone columns in prediction features: {sorted(set(problems))}")


def assert_feature_contract(feature_columns=None) -> None:
    """Ensure the model feature list matches the documented contract exactly."""
    expected = list(config.PREDICTION_FEATURES)
    actual = expected if feature_columns is None else list(feature_columns)
    if actual != expected:
        raise ValueError(
            "Prediction feature columns do not match config.PREDICTION_FEATURES.\n"
            f"Expected: {expected}\nActual:   {actual}"
        )
    assert_no_leakage(actual)


def validate_prediction_base(df: pd.DataFrame) -> None:
    """Validate the cached prediction table before feature building/training."""
    required = list(config.PREDICTION_COLUMNS)
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Prediction dataset is missing required columns: {missing}")

    duplicated = df.duplicated(subset=config.PREDICTION_JOIN_KEYS, keep=False)
    if duplicated.any():
        raise ValueError(
            f"Duplicate rows on {config.PREDICTION_JOIN_KEYS}: "
            f"{int(duplicated.sum())} rows"
        )

    if not df[config.TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(f"Target column {config.TARGET_COLUMN!r} must contain only 0/1")

    medal_flag = df[config.COLOR_TARGET_COLUMN].notna()
    target_flag = df[config.TARGET_COLUMN].eq(1)
    if not (medal_flag == target_flag).all():
        raise ValueError(
            f"{config.COLOR_TARGET_COLUMN!r} and {config.TARGET_COLUMN!r} are inconsistent"
        )

    medal_values = df.loc[medal_flag, config.COLOR_TARGET_COLUMN]
    unexpected = sorted(set(medal_values.unique()) - set(config.COLOR_CLASSES))
    if unexpected:
        raise ValueError(f"Unexpected medal color values: {unexpected}")


# ---------------------------------------------------------------------------
# Pre-event delegation features
# ---------------------------------------------------------------------------
def build_delegation_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Build one row per country from pre-event roster/participation columns only.

    No target or result column is read here. The returned table can be saved and
    reused at inference for a country's pre-known delegation profile.
    """
    required = [
        "athlete_code",
        "country_code",
        "sport",
        "event",
        "is_team_event",
        "athlete_gender",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Cannot build delegation profile; missing columns: {missing}")

    work = df[required].dropna(subset=["country_code"]).copy()
    work["is_team_event"] = pd.to_numeric(work["is_team_event"], errors="coerce")

    # Athlete counts/share are based on unique athletes per delegation.
    athletes = (
        work[["country_code", "athlete_code", "athlete_gender"]]
        .drop_duplicates(subset=["country_code", "athlete_code"])
        .copy()
    )
    athletes["_is_female"] = athletes["athlete_gender"].eq("Female").astype(float)

    n_athletes = (
        athletes.groupby("country_code")["athlete_code"]
        .nunique()
        .rename("delegation_n_athletes")
    )
    female_share = (
        athletes.groupby("country_code")["_is_female"]
        .mean()
        .rename("delegation_female_share")
    )
    n_sports = (
        work.groupby("country_code")["sport"]
        .nunique()
        .rename("delegation_n_sports")
    )
    n_events = (
        work[["country_code", "sport", "event"]]
        .drop_duplicates()
        .groupby("country_code")
        .size()
        .rename("delegation_n_events")
    )
    team_share = (
        work.groupby("country_code")["is_team_event"]
        .mean()
        .rename("delegation_team_event_share")
    )

    profile = pd.concat(
        [n_athletes, n_sports, n_events, team_share, female_share], axis=1
    ).reset_index()
    return profile[["country_code", *config.PREDICTION_DELEGATION_FEATURES]]


def attach_delegation_features(
    df: pd.DataFrame, delegation_profile: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Attach pre-event delegation aggregates by country_code."""
    work = df.drop(
        columns=[c for c in config.PREDICTION_DELEGATION_FEATURES if c in df.columns],
        errors="ignore",
    ).copy()
    profile = (
        build_delegation_profile(work)
        if delegation_profile is None
        else delegation_profile.copy()
    )
    missing = [
        column
        for column in ["country_code", *config.PREDICTION_DELEGATION_FEATURES]
        if column not in profile.columns
    ]
    if missing:
        raise ValueError(f"Delegation profile is missing columns: {missing}")
    profile = profile[["country_code", *config.PREDICTION_DELEGATION_FEATURES]]
    return work.merge(profile, on="country_code", how="left", validate="many_to_one")


# ---------------------------------------------------------------------------
# Feature frame
# ---------------------------------------------------------------------------
def add_athlete_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive age, height missing indicator and combined sport-event key."""
    work = df.copy()
    birth_date = pd.to_datetime(work["birth_date"], errors="coerce")
    reference_date = pd.Timestamp(config.PREDICTION_OPENING_DAY)
    work["age"] = (reference_date - birth_date).dt.days / 365.25

    work["height"] = pd.to_numeric(work["height"], errors="coerce")
    work["height_missing"] = work["height"].isna().astype(int)
    work["is_team_event"] = pd.to_numeric(work["is_team_event"], errors="coerce")

    # Event labels like "Men" repeat across sports; combine sport + event.
    work["sport_event"] = (
        work["sport"].astype("string") + " | " + work["event"].astype("string")
    )
    return work


def build_feature_frame(
    df: pd.DataFrame,
    delegation_profile: pd.DataFrame | None = None,
    drop_incomplete: bool = True,
) -> pd.DataFrame:
    """Build the engineered frame used by training and inference.

    Parameters
    ----------
    df:
        Prediction rows (training table) or inference rows containing at least
        `config.PREDICTION_INPUT_COLUMNS`.
    delegation_profile:
        Optional precomputed country profile. If omitted, it is derived from
        `df` using pre-event roster columns only.
    drop_incomplete:
        Drop rows missing `birth_date` or `athlete_gender` (training default).
    """
    missing = [column for column in config.PREDICTION_INPUT_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Prediction frame is missing required input columns: {missing}")

    work = df.copy()
    if drop_incomplete:
        work = work.dropna(subset=config.PREDICTION_REQUIRED_COMPLETE_COLUMNS)
    work = work.reset_index(drop=True)

    work = add_athlete_features(work)
    work = attach_delegation_features(work, delegation_profile=delegation_profile)

    assert_feature_contract()
    return work


def prepare_training_data(
    df: pd.DataFrame, delegation_profile: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Validate and build training frames for the binary and color models.

    Returns
    -------
    frame, X, y_medaled, X_color, y_color
        `X_color`/`y_color` are the subset of rows that won a medal, ready for
        the second stage 3-class color classifier.
    """
    validate_prediction_base(df)
    frame = build_feature_frame(
        df, delegation_profile=delegation_profile, drop_incomplete=True
    )
    assert_feature_contract()

    X = frame[config.PREDICTION_FEATURES].copy()
    y_medaled = frame[config.TARGET_COLUMN].astype(int).copy()

    medaled_mask = y_medaled.eq(1)
    X_color = X.loc[medaled_mask].copy()
    y_color = frame.loc[medaled_mask, config.COLOR_TARGET_COLUMN].copy()
    unexpected = sorted(set(y_color.unique()) - set(config.COLOR_CLASSES))
    if unexpected:
        raise ValueError(f"Unexpected medal color targets: {unexpected}")

    return frame, X, y_medaled, X_color, y_color


# ---------------------------------------------------------------------------
# Preprocessing pipeline (fit on training data only)
# ---------------------------------------------------------------------------
class HeightGroupImputer(BaseEstimator, TransformerMixin):
    """Median-impute height using training medians by sport + athlete_gender."""

    def __init__(self, group_columns: tuple[str, ...] = tuple(config.PREDICTION_HEIGHT_GROUP_COLUMNS)):
        self.group_columns = group_columns

    def _as_frame(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        array = np.asarray(X)
        columns = ["height", *self.group_columns][: array.shape[1]]
        return pd.DataFrame(array, columns=columns)

    def fit(self, X, y=None):
        frame = self._as_frame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]

        height = pd.to_numeric(frame["height"], errors="coerce")
        self.global_median_ = float(height.median()) if height.notna().any() else 0.0

        keys = [column for column in self.group_columns]
        grouped = (
            frame[keys]
            .assign(_height=height)
            .groupby(keys, dropna=True)["_height"]
            .median()
        )
        self.group_medians_ = grouped.dropna()
        return self

    def transform(self, X):
        frame = self._as_frame(X)
        height = pd.to_numeric(frame["height"], errors="coerce")
        keys = list(self.group_columns)

        if len(keys) == 1:
            fill = frame[keys[0]].map(self.group_medians_)
        else:
            index = pd.MultiIndex.from_frame(frame[keys])
            fill = pd.Series(
                self.group_medians_.reindex(index).to_numpy(),
                index=frame.index,
            )

        filled = height.fillna(fill).fillna(self.global_median_)
        return filled.to_numpy(dtype=float).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(["height"], dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Create the sklearn preprocessing pipeline shared by all models."""
    height_columns = ["height", *config.PREDICTION_HEIGHT_GROUP_COLUMNS]
    other_numeric = [
        column for column in config.PREDICTION_NUMERIC_FEATURES if column != "height"
    ]

    height_pipeline = Pipeline(
        steps=[
            ("group_median_imputer", HeightGroupImputer()),
            ("scaler", StandardScaler()),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("height", height_pipeline, height_columns),
            ("num", numeric_pipeline, other_numeric),
            ("cat", categorical_pipeline, config.PREDICTION_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor
