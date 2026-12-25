"""Training, experiments and tracking for the country sport-profile clustering model.

Run from the project root:

    python src/train_clustering.py --build-data           # rebuild data/processed/country_profile.csv
    python src/train_clustering.py --sweep-local          # local sweep on the final feature set (no W&B)
    python src/train_clustering.py --final                # fit the final model, save everything to models/

    python src/train_clustering.py --wandb all            # dataset -> feature selection -> sweeps -> final model
    python src/train_clustering.py --wandb dataset final  # or any subset

W&B needs `wandb login` (or the WANDB_API_KEY environment variable) first, and
`config.WANDB_ENTITY` set to the account/team that should own the runs.
"""

from __future__ import annotations

import argparse
import json
import warnings
from itertools import product

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

import config
import data_pipeline
import features

K_RANGE = list(range(2, 9))

# scikit-learn announces a default change for HDBSCAN(copy=...); harmless here.
warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.cluster\._hdbscan")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_clusterer(cfg: dict, seed: int = config.RANDOM_SEED):
    """Create an (unfitted) clustering model from a config dict."""
    algo = cfg["algo"]
    if algo == "kmeans":
        return KMeans(
            n_clusters=int(cfg["k"]),
            init=cfg.get("init", "k-means++"),
            n_init=10,
            random_state=seed,
        )
    if algo == "gmm":
        return GaussianMixture(
            n_components=int(cfg["k"]),
            covariance_type=cfg.get("covariance_type", "full"),
            n_init=5,
            random_state=seed,
        )
    if algo == "agglo":
        return AgglomerativeClustering(
            n_clusters=int(cfg["k"]), linkage=cfg.get("linkage", "ward")
        )
    if algo == "hdbscan":
        min_samples = cfg.get("min_samples")
        if min_samples == "auto":        # W&B sweeps cannot hold None
            min_samples = None
        return HDBSCAN(
            min_cluster_size=int(cfg["min_cluster_size"]), min_samples=min_samples
        )
    raise ValueError(f"Unknown algorithm: {algo}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def cluster_metrics(Z: np.ndarray, labels: np.ndarray, model=None) -> dict:
    """Internal quality metrics. HDBSCAN noise points (label -1) are ignored."""
    mask = labels != -1
    Zm, lm = Z[mask], labels[mask]
    ids, counts = np.unique(lm, return_counts=True)

    out = {
        "n_clusters": len(ids),
        "min_size": int(counts.min()) if len(ids) else 0,
        "noise_frac": float(1 - mask.mean()),
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski": np.nan,
    }
    if len(ids) >= 2:
        out["silhouette"] = silhouette_score(Zm, lm)
        out["davies_bouldin"] = davies_bouldin_score(Zm, lm)
        out["calinski"] = calinski_harabasz_score(Zm, lm)
    if isinstance(model, GaussianMixture):    # only comparable between GMMs
        out["bic"], out["aic"] = model.bic(Z), model.aic(Z)
    return out


def stability(Z: np.ndarray, cfg: dict, ref_labels: np.ndarray, n_rep: int = 10, frac: float = 0.8) -> float:
    """Mean Adjusted Rand Index between full-data labels and refits on random subsamples."""
    rng = np.random.default_rng(0)
    scores = []
    for r in range(n_rep):
        idx = rng.choice(len(Z), int(frac * len(Z)), replace=False)
        labels = build_clusterer(cfg, seed=r).fit_predict(Z[idx])
        scores.append(adjusted_rand_score(ref_labels[idx], labels))
    return float(np.mean(scores))


def run_experiment(cfg: dict, df: pd.DataFrame) -> dict:
    """Fit one configuration and return {config + metrics}. No W&B calls here."""
    feats = config.FEATURE_SETS[cfg.get("fset", config.FINAL_FEATURE_SET)]
    Z = features.build_preprocessor(feats, cfg.get("pca", False)).fit_transform(df[feats])
    model = build_clusterer(cfg)
    labels = model.fit_predict(Z)

    metrics = cluster_metrics(Z, labels, model)
    metrics["stability"] = stability(Z, cfg, labels)
    return {**cfg, **metrics}


# ---------------------------------------------------------------------------
# Sweeps (local)
# ---------------------------------------------------------------------------
def default_grids(fsets: list[str], pca: list[bool] | None = None) -> list[dict]:
    """One hyperparameter grid per algorithm, crossed with the given feature sets."""
    pca = pca if pca is not None else [False]
    return [
        {"algo": ["kmeans"], "k": K_RANGE, "init": ["k-means++", "random"], "pca": pca, "fset": fsets},
        {"algo": ["gmm"], "k": K_RANGE, "covariance_type": ["full", "tied", "diag", "spherical"], "pca": pca, "fset": fsets},
        {"algo": ["agglo"], "k": K_RANGE, "linkage": ["ward", "complete", "average"], "pca": pca, "fset": fsets},
        {"algo": ["hdbscan"], "min_cluster_size": [3, 5, 8, 10], "min_samples": [None, 3, 5], "pca": pca, "fset": fsets},
    ]


def expand(grid: dict):
    """Yield every combination of a {name: [values]} grid as a config dict."""
    keys = list(grid)
    for combo in product(*grid.values()):
        yield dict(zip(keys, combo))


def sweep(df: pd.DataFrame, grids: list[dict]) -> pd.DataFrame:
    """Run every configuration of every grid; failures are reported, not fatal."""
    rows = []
    for grid in grids:
        for cfg in expand(grid):
            try:
                rows.append(run_experiment(cfg, df))
            except Exception as exc:    # noqa: BLE001 - keep sweeping
                print("failed:", cfg, exc)
    return pd.DataFrame(rows)


def select_best(res: pd.DataFrame, min_size: int = 5, min_stab: float = 0.8, max_noise: float = 0.1) -> pd.DataFrame:
    """Apply the selection rule: no tiny clusters, stable, little noise; rank by silhouette."""
    ok = res[
        (res.min_size >= min_size)
        & (res.stability >= min_stab)
        & (res.noise_frac <= max_noise)
        & (res.silhouette.notna())
    ]
    return ok.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True])


# ---------------------------------------------------------------------------
# Final model
# ---------------------------------------------------------------------------
PROFILE_COLS = (
    ["n_athletes", "n_sports", "mix_entropy"] + config.SHARE_COLS
    + ["Total", "Gold Medal", "medals_per_athlete"]
)

# Sanity rules tying each cluster NAME to a signature in its profile. K-Means may
# renumber clusters if the data or library version changes; these rules catch a
# name that no longer matches the cluster carrying that number.
NAME_RULES = {
    "Small Delegations": ("n_athletes", "min"),
    "Large All-Round Delegations": ("n_athletes", "max"),
    "Team-Ball Nations": ("share_team_ball", "max"),
    "Combat Sports Nations": ("share_combat_strength", "max"),
    "Athletics Specialists": ("share_athletics", "max"),
    "Precision & Racket Nations": ("share_precision_other", "max"),
}


def closeness_scores(pipe: Pipeline, X: pd.DataFrame, tau: float) -> np.ndarray:
    """Soft assignment for K-Means: softmax of -squared distance / tau over the centroids.

    Not a calibrated probability: a 'how clearly does this profile fit' score
    (rows sum to 1). `tau` is the typical squared distance to the own centroid.
    """
    Z = pipe[:-1].transform(X)
    d2 = pipe[-1].transform(Z) ** 2
    scores = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / tau)
    return scores / scores.sum(axis=1, keepdims=True)


def check_cluster_names(profile: pd.DataFrame, names: dict[int, str]) -> list[str]:
    """Return a list of problems (empty if every name matches its cluster's profile)."""
    problems = []
    if set(profile.index) != set(names):
        problems.append(f"model has clusters {sorted(profile.index)} but CLUSTER_NAMES has {sorted(names)}")
        return problems
    for cluster_id, name in names.items():
        rule = NAME_RULES.get(name)
        if rule is None:
            continue
        column, how = rule
        expected = profile[column].idxmax() if how == "max" else profile[column].idxmin()
        if expected != cluster_id:
            problems.append(f"'{name}' is cluster {cluster_id}, but {column} is {how} in cluster {expected}")
    return problems


def train_final(df: pd.DataFrame, strict_names: bool = True, save: bool = True) -> dict:
    """Fit the final pipeline, profile the clusters and (optionally) save every artifact to models/."""
    cfg = dict(config.FINAL_CLUSTER_CONFIG)
    feats = config.FEATURE_SETS[config.FINAL_FEATURE_SET]
    X = df[feats]

    pipe = Pipeline([("prep", features.build_preprocessor(feats)), ("km", build_clusterer(cfg))]).fit(X)
    labels = pipe.predict(X)
    Z = pipe[:-1].transform(X)

    metrics = cluster_metrics(Z, labels, pipe["km"])
    metrics["stability"] = stability(Z, cfg, labels)
    tau = float(pipe["km"].inertia_ / len(df))
    confidence = closeness_scores(pipe, X, tau).max(axis=1)

    names = dict(config.CLUSTER_NAMES)
    assignments = pd.DataFrame({"cluster": labels, "confidence": confidence}, index=df.index)
    assignments["cluster_name"] = assignments["cluster"].map(names)

    grouped = df.assign(cluster=labels).groupby("cluster")
    profile = grouped[PROFILE_COLS].mean().round(3)
    profile["n_countries"] = grouped.size()
    profile["avg_confidence"] = assignments.groupby("cluster")["confidence"].mean().round(3)
    profile["name"] = profile.index.map(names)

    problems = check_cluster_names(profile, names)
    if problems:
        message = "Cluster names no longer match the model:\n  - " + "\n  - ".join(problems)
        if strict_names:
            raise ValueError(message + "\nUpdate config.CLUSTER_NAMES (or pass --no-name-check).")
        print("WARNING:", message)

    model_config = {
        "feature_set": config.FINAL_FEATURE_SET,
        "features": feats,
        "model_config": cfg,
        "tau": tau,
        "global_share": data_pipeline.load_global_share().to_dict(),
        "metrics": {k: float(v) for k, v in metrics.items()},
        "n_countries": int(len(df)),
        "sklearn_version": sklearn.__version__,
    }
    result = {
        "pipeline": pipe, "Z": Z, "labels": labels, "metrics": metrics, "tau": tau,
        "assignments": assignments, "profile": profile, "names": names, "model_config": model_config,
    }
    if save:
        save_cluster_artifacts(result)
    return result


def cluster_artifact_paths() -> list:
    return [
        config.CLUSTER_MODEL_PATH, config.CLUSTER_NAMES_PATH, config.CLUSTER_CONFIG_PATH,
        config.CLUSTER_PROFILE_PATH, config.COUNTRY_CLUSTERS_PATH,
    ]


def save_cluster_artifacts(result: dict) -> None:
    """Write model, names, config, profile table and country assignments to models/."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["pipeline"], config.CLUSTER_MODEL_PATH)
    with open(config.CLUSTER_NAMES_PATH, "w") as f:
        json.dump({str(k): v for k, v in result["names"].items()}, f, indent=2)
    with open(config.CLUSTER_CONFIG_PATH, "w") as f:
        json.dump(result["model_config"], f, indent=2)
    result["profile"].to_csv(config.CLUSTER_PROFILE_PATH)
    result["assignments"].to_csv(config.COUNTRY_CLUSTERS_PATH)
    print("Saved:", ", ".join(p.name for p in cluster_artifact_paths()), "->", config.MODELS_DIR)


# ---------------------------------------------------------------------------
# Weights & Biases tracking (imports wandb lazily so the rest works without it)
# ---------------------------------------------------------------------------
METRIC_KEYS = ["n_clusters", "min_size", "noise_frac", "silhouette", "davies_bouldin",
               "calinski", "stability", "bic", "aic"]


def _wandb():
    try:
        import wandb
    except ImportError as exc:
        raise SystemExit("wandb is not installed: pip install wandb") from exc
    return wandb


def _init(wandb, **kwargs):
    return wandb.init(project=config.WANDB_PROJECT_CLUSTERING, entity=config.WANDB_ENTITY, **kwargs)


def _log_metrics(run, result: dict) -> None:
    run.log({k: result[k] for k in METRIC_KEYS if k in result and pd.notna(result[k])})


def wandb_log_dataset() -> None:
    """Log the processed country table as a versioned dataset artifact."""
    wandb = _wandb()
    df = data_pipeline.load_country_data()
    run = _init(wandb, job_type="dataset-upload", tags=["clustering"])
    artifact = wandb.Artifact(
        config.WANDB_DATASET_NAME,
        type="dataset",
        description="One row per country: delegation size, smoothed sport-family mix, entropy; "
                    "medals are kept for profiling only.",
        metadata={"n_countries": len(df), "columns": list(df.columns)},
    )
    artifact.add_file(str(config.PROCESSED_COUNTRY_PATH))
    artifact.add_file(str(config.PROCESSED_GLOBAL_SHARE_PATH))
    run.log_artifact(artifact)
    run.finish()


def wandb_feature_selection(df: pd.DataFrame) -> None:
    """One run per (feature set, k) with K-Means: shows why the sport-mix features were added."""
    wandb = _wandb()
    for fset in config.FEATURE_SETS:
        for k in K_RANGE:
            cfg = {"algo": "kmeans", "k": k, "init": "k-means++", "pca": False, "fset": fset}
            result = run_experiment(cfg, df)
            run = _init(wandb, job_type="experiment", group="feature-selection",
                        name=f"{fset}-k{k}", config=cfg, tags=["clustering", "feature-selection"])
            _log_metrics(run, result)
            run.finish()


def build_sweep_config(grid: dict, name: str) -> dict:
    """Turn one {param: [values]} grid into a W&B grid-sweep definition (None -> 'auto')."""
    params = {}
    for key, values in grid.items():
        values = ["auto" if v is None else v for v in values]
        params[key] = {"value": values[0]} if len(values) == 1 else {"values": values}
    return {
        "method": "grid",
        "name": name,
        "metric": {"name": "silhouette", "goal": "maximize"},
        "parameters": params,
    }


def _sweep_job(run, df: pd.DataFrame) -> None:
    """Body of one sweep run: read the hyperparameters W&B chose, fit, log metrics."""
    result = run_experiment(dict(run.config), df)
    _log_metrics(run, result)


def wandb_sweeps(df: pd.DataFrame) -> None:
    """One grid sweep per algorithm on the final feature set."""
    wandb = _wandb()
    for grid in default_grids([config.FINAL_FEATURE_SET]):
        algo = grid["algo"][0]
        n_runs = len(list(expand(grid)))
        sweep_id = wandb.sweep(
            build_sweep_config(grid, f"{algo}-{config.FINAL_FEATURE_SET}"),
            project=config.WANDB_PROJECT_CLUSTERING, entity=config.WANDB_ENTITY,
        )

        def job() -> None:
            run = wandb.init()
            try:
                _sweep_job(run, df)
            finally:
                run.finish()

        wandb.agent(sweep_id, function=job, project=config.WANDB_PROJECT_CLUSTERING,
                    entity=config.WANDB_ENTITY, count=n_runs)


def pca_scatter_figure(Z: np.ndarray, labels: np.ndarray, names: dict[int, str]):
    """2D PCA projection of the preprocessed countries, coloured by cluster."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    points = PCA(n_components=2, random_state=config.RANDOM_SEED).fit_transform(Z)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for cluster_id in sorted(set(labels)):
        mask = labels == cluster_id
        ax.scatter(points[mask, 0], points[mask, 1], s=22, alpha=0.85,
                   label=f"{cluster_id}: {names.get(cluster_id, '')}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Countries by sport profile (PCA of model features)")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def wandb_final(df: pd.DataFrame, strict_names: bool = True) -> None:
    """Train the final model, log metrics/plots, and register the model artifact."""
    wandb = _wandb()
    import matplotlib.pyplot as plt

    run = _init(wandb, job_type="final-model", tags=["clustering", "final"],
                config={**config.FINAL_CLUSTER_CONFIG, "fset": config.FINAL_FEATURE_SET})
    try:
        run.use_artifact(f"{config.WANDB_DATASET_NAME}:latest")      # lineage: dataset -> model
    except Exception as exc:    # noqa: BLE001
        print(f"WARNING: dataset artifact not found ({exc}). Run `--wandb dataset` first for lineage.")

    result = train_final(df, strict_names=strict_names, save=True)
    _log_metrics(run, result["metrics"])
    run.summary["tau"] = result["tau"]

    fig = pca_scatter_figure(result["Z"], result["labels"], result["names"])
    run.log({
        "cluster_profile": wandb.Table(dataframe=result["profile"].reset_index()),
        "country_clusters": wandb.Table(dataframe=result["assignments"].reset_index()),
        "pca_scatter": wandb.Image(fig),
    })
    plt.close(fig)

    artifact = wandb.Artifact(
        config.WANDB_CLUSTER_MODEL_NAME,
        type="model",
        description="K-Means country sport-profile clustering (sklearn Pipeline: preprocessing + KMeans).",
        metadata={**result["model_config"], "cluster_names": {str(k): v for k, v in result["names"].items()}},
    )
    for path in cluster_artifact_paths():
        artifact.add_file(str(path))
    logged = run.log_artifact(artifact, aliases=["champion"])

    if config.WANDB_REGISTRY_TARGET:
        try:
            logged.wait()
            run.link_artifact(logged, config.WANDB_REGISTRY_TARGET)
        except Exception as exc:    # noqa: BLE001
            print(f"WARNING: could not link to registry {config.WANDB_REGISTRY_TARGET!r}: {exc}")
    run.finish()


WANDB_STEPS = ["dataset", "features", "sweeps", "final"]


def run_wandb_steps(steps: list[str], strict_names: bool = True) -> None:
    """Run the requested W&B steps in a fixed, sensible order."""
    wanted = WANDB_STEPS if "all" in steps else [s for s in WANDB_STEPS if s in steps]
    df = data_pipeline.load_country_data()
    for step in wanted:
        print(f"--- W&B: {step} ---")
        if step == "dataset":
            wandb_log_dataset()
        elif step == "features":
            wandb_feature_selection(df)
        elif step == "sweeps":
            wandb_sweeps(df)
        elif step == "final":
            wandb_final(df, strict_names=strict_names)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-data", action="store_true", help="rebuild the country table from the raw CSVs")
    parser.add_argument("--sweep-local", action="store_true", help="run the sweep locally (no W&B) and print the best configs")
    parser.add_argument("--fsets", nargs="+", default=[config.FINAL_FEATURE_SET], choices=list(config.FEATURE_SETS))
    parser.add_argument("--final", action="store_true", help="fit the final model and save all artifacts to models/")
    parser.add_argument("--no-name-check", action="store_true", help="do not fail if cluster names do not match the profiles")
    parser.add_argument("--wandb", nargs="+", choices=WANDB_STEPS + ["all"], help="W&B steps to run")
    args = parser.parse_args()

    if args.build_data:
        df = data_pipeline.load_country_data(force_rebuild=True)
        print(f"Saved {config.PROCESSED_COUNTRY_PATH}  shape={df.shape}")

    if args.sweep_local:
        df = data_pipeline.load_country_data()
        results = sweep(df, default_grids(args.fsets))
        best = select_best(results, min_size=8)
        cols = ["fset", "algo", "k", "init", "covariance_type", "silhouette", "davies_bouldin", "stability", "min_size"]
        print(f"{len(results)} configurations, {len(best)} pass the selection rule")
        print(best.head(10)[[c for c in cols if c in best.columns]].to_string())

    if args.final:
        result = train_final(data_pipeline.load_country_data(), strict_names=not args.no_name_check)
        print(result["profile"][["n_countries", "avg_confidence", "name"]].to_string())

    if args.wandb:
        run_wandb_steps(args.wandb, strict_names=not args.no_name_check)


if __name__ == "__main__":
    main()