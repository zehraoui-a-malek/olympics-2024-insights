"""Feature engineering for the country sport-profile clustering model.

Everything that turns raw athlete data (or what-if inputs from the app) into
model features lives here, so training and inference cannot drift apart.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import config

FAMILY_OF = {
    discipline: family
    for family, disciplines in config.SPORT_FAMILIES.items()
    for discipline in disciplines
}


# ---------------------------------------------------------------------------
# Sport-mix features
# ---------------------------------------------------------------------------
def family_counts(athlete_disciplines: pd.DataFrame) -> pd.DataFrame:
    """Count athlete-discipline pairs per country and sport family.

    Input: one row per (athlete, discipline) with columns `country_code` and
    `disciplines`. Output: one row per country, one column per family.
    """
    pairs = athlete_disciplines.dropna(subset=["disciplines"]).copy()
    pairs["family"] = pairs["disciplines"].map(FAMILY_OF)

    unmapped = pairs.loc[pairs["family"].isna(), "disciplines"].unique()
    if len(unmapped):
        raise ValueError(
            f"Disciplines missing from config.SPORT_FAMILIES: {sorted(unmapped)}"
        )

    counts = pairs.groupby(["country_code", "family"]).size().unstack(fill_value=0)
    return counts.reindex(columns=config.FAMILY_NAMES, fill_value=0)


def global_share_from_counts(counts: pd.DataFrame) -> pd.Series:
    """World-wide share of each sport family (sums to 1)."""
    return counts.sum() / counts.values.sum()


def smooth_shares(
    counts: pd.DataFrame,
    global_share: pd.Series,
    alpha: float = config.SHARE_SMOOTHING_ALPHA,
) -> pd.DataFrame:
    """Shrink each country's sport mix toward the global mix.

    share = (count + alpha * global_share) / (n + alpha)
    Countries with few athletes get pulled strongly toward the average, big
    delegations barely change. Rows still sum to 1.
    """
    n = counts.sum(axis=1)
    smoothed = counts.add(alpha * global_share, axis=1).div(n + alpha, axis=0)
    smoothed.columns = config.SHARE_COLS
    return smoothed


def mix_entropy(shares) -> np.ndarray:
    """Normalised Shannon entropy (0..1) of smoothed family shares, row by row."""
    s = np.clip(np.asarray(shares, dtype=float), 1e-12, 1.0)
    return -(s * np.log(s)).sum(axis=1) / np.log(s.shape[1])


def make_country_features(
    n_athletes: float,
    n_sports: float,
    shares: dict[str, float],
    global_share: pd.Series,
    alpha: float = config.SHARE_SMOOTHING_ALPHA,
) -> pd.DataFrame:
    """Build the one-row model input for a what-if country (used by the app).

    `shares` maps family name -> relative weight (any positive scale, missing
    families count as 0); it is normalised, turned into counts using
    `n_athletes`, then smoothed exactly like in training.
    """
    weights = pd.Series(shares, dtype=float).reindex(config.FAMILY_NAMES).fillna(0.0)
    if weights.sum() <= 0:
        raise ValueError("At least one sport family must have a positive share")

    counts = pd.DataFrame(
        [(weights / weights.sum()).to_numpy() * n_athletes],
        columns=config.FAMILY_NAMES,
    )
    global_share = pd.Series(global_share).reindex(config.FAMILY_NAMES)
    smoothed = smooth_shares(counts, global_share, alpha)

    row = smoothed.copy()
    row["n_athletes"] = float(n_athletes)
    row["n_sports"] = float(n_sports)
    row["mix_entropy"] = mix_entropy(smoothed)
    return row[config.FEATURE_SETS[config.FINAL_FEATURE_SET]]


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------
def build_preprocessor(features: list[str], pca: bool = False, pca_var: float = 0.95) -> Pipeline:
    """log1p on counts, sqrt on shares, standardise, optional PCA.

    Works on a DataFrame that contains (at least) the columns in `features`.
    """
    log_cols = [c for c in features if c in config.COUNT_COLS]
    sqrt_cols = [c for c in features if c.startswith("share_")]

    transform = ColumnTransformer(
        [
            ("log", FunctionTransformer(np.log1p), log_cols),
            ("sqrt", FunctionTransformer(np.sqrt), sqrt_cols),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    steps = [("prep", transform), ("scale", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=pca_var, random_state=config.RANDOM_SEED)))
    return Pipeline(steps)