"""Train, evaluate, and save the Paris 2024 medal prediction models.

Local workflow (default):

    python src/train_prediction.py

    - validates/loads data/processed/prediction_base.parquet
    - builds pre-event features via prediction_features.py
    - holds out 20% of athletes (grouped, seed 42)
    - trains Dummy + LogisticRegression baselines
    - tunes XGBoost with 5-fold StratifiedGroupKFold by athlete
    - tunes the binary decision threshold on out-of-fold predictions
    - trains/compares the second-stage 3-class medal-color model
    - runs an event-grouped sensitivity check
    - computes global SHAP feature importance for the binary medal model
    - saves models, threshold/config, delegation lookup, SHAP artifacts, metrics, and summary

W&B is optional and not called unless requested:

    python src/train_prediction.py --wandb              # log final run/artifacts
    python src/train_prediction.py --wandb-sweep        # run W&B hyperparameter sweep

The project/entity can be overridden with WANDB_PROJECT_PREDICTION / WANDB_ENTITY.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config
import data_pipeline
import explainability as ex
import prediction_features as pf

N_SPLITS = 5
COLOR_TO_INT = {label: idx for idx, label in enumerate(config.COLOR_CLASSES)}
INT_TO_COLOR = {idx: label for label, idx in COLOR_TO_INT.items()}

XGB_GRID = [
    {
        "max_depth": 4,
        "learning_rate": 0.05,
        "n_estimators": 300,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "scale_pos_weight": "auto",
    },
    {
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 300,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "scale_pos_weight": "auto",
    },
    {
        "max_depth": 4,
        "learning_rate": 0.10,
        "n_estimators": 250,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "scale_pos_weight": "auto",
    },
    {
        "max_depth": 6,
        "learning_rate": 0.10,
        "n_estimators": 250,
        "min_child_weight": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "scale_pos_weight": "auto",
    },
]


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def _clean(obj):
    """Convert numpy scalars/arrays to plain JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(key): _clean(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 6)
    return obj


def binary_metrics(y_true, proba, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        "support": {
            "negative": int((y_true == 0).sum()),
            "positive": int((y_true == 1).sum()),
        },
        "predicted_positive": int(pred.sum()),
    }


def tune_threshold(y_true, proba) -> tuple[float, float]:
    """Pick the probability threshold that maximizes F1 on OOF predictions."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_idx = int(np.nanargmax(f1))
    return float(thresholds[best_idx]), float(f1[best_idx])


def multiclass_metrics(y_true, y_pred, labels) -> dict:
    labels = list(labels)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "confusion_matrix": {
            "labels": labels,
            "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def resolve_xgb_params(params: dict, y) -> dict:
    resolved = dict(params)
    if resolved.get("scale_pos_weight") == "auto":
        y_arr = np.asarray(y).astype(int)
        positives = max(int((y_arr == 1).sum()), 1)
        negatives = int((y_arr == 0).sum())
        resolved["scale_pos_weight"] = negatives / positives
    resolved.setdefault("objective", "binary:logistic")
    resolved.setdefault("eval_metric", "aucpr")
    resolved.setdefault("tree_method", "hist")
    resolved.setdefault("n_jobs", -1)
    resolved.setdefault("random_state", config.RANDOM_SEED)
    return resolved


def build_binary_xgb(params: dict, y) -> Pipeline:
    xgb_params = resolve_xgb_params(params, y)
    return Pipeline(
        steps=[
            ("preprocessor", pf.build_preprocessor()),
            ("classifier", XGBClassifier(**xgb_params)),
        ]
    )


def build_binary_logreg() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", pf.build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=config.RANDOM_SEED,
                ),
            ),
        ]
    )


def positive_proba(model, X) -> np.ndarray:
    classifier = model.steps[-1][1] if isinstance(model, Pipeline) else model
    proba = model.predict_proba(X)
    classes = list(classifier.classes_)
    if 1 in classes:
        return proba[:, classes.index(1)]
    return proba[:, -1]


def build_color_logreg() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", pf.build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=config.RANDOM_SEED,
                ),
            ),
        ]
    )


def build_color_xgb() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", pf.build_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    objective="multi:softprob",
                    num_class=len(config.COLOR_CLASSES),
                    eval_metric="mlogloss",
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    min_child_weight=1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=config.RANDOM_SEED,
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Split / cross-validation
# ---------------------------------------------------------------------------
def make_athlete_holdout(frame: pd.DataFrame, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Take one stratified-grouped fold as 80/20 athlete-grouped test holdout."""
    groups = frame[config.PREDICTION_GROUP_COLUMN].to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=config.RANDOM_SEED
    )
    train_idx, test_idx = next(splitter.split(frame[config.PREDICTION_FEATURES], y, groups))
    overlap = set(groups[train_idx]) & set(groups[test_idx])
    if overlap:
        raise RuntimeError(f"Athlete leakage between train and test: {len(overlap)} groups")
    return np.sort(train_idx), np.sort(test_idx)


def cv_binary_xgb(
    X: pd.DataFrame, y: pd.Series, groups, params: dict
) -> dict:
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=config.RANDOM_SEED
    )
    oof = np.zeros(len(y), dtype=float)
    fold_metrics = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y, groups)):
        model = build_binary_xgb(params, y.iloc[train_idx])
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = positive_proba(model, X.iloc[val_idx])
        oof[val_idx] = proba
        metrics = binary_metrics(y.iloc[val_idx], proba, 0.5)
        metrics["fold"] = fold
        fold_metrics.append(metrics)
        print(
            f"  fold {fold + 1}/{N_SPLITS}: pr_auc={metrics['pr_auc']:.4f} "
            f"roc_auc={metrics['roc_auc']:.4f} f1@0.5={metrics['f1']:.4f}",
            flush=True,
        )
    return {
        "fold_metrics": fold_metrics,
        "mean_pr_auc": float(np.mean([m["pr_auc"] for m in fold_metrics])),
        "mean_roc_auc": float(np.mean([m["roc_auc"] for m in fold_metrics])),
        "mean_f1_at_0_5": float(np.mean([m["f1"] for m in fold_metrics])),
        "oof_metrics_at_0_5": binary_metrics(y, oof, 0.5),
        "oof_proba": oof,
    }


def tune_binary_xgb(
    X_train: pd.DataFrame, y_train: pd.Series, groups_train
) -> tuple[list[dict], dict, dict]:
    results = []
    payloads = []
    for idx, params in enumerate(XGB_GRID, start=1):
        print(f"--- tuning XGB config {idx}/{len(XGB_GRID)}: {params}", flush=True)
        cv = cv_binary_xgb(X_train, y_train, groups_train, params)
        summary = {
            "params": params,
            "mean_pr_auc": cv["mean_pr_auc"],
            "mean_roc_auc": cv["mean_roc_auc"],
            "mean_f1_at_0_5": cv["mean_f1_at_0_5"],
            "fold_metrics": cv["fold_metrics"],
        }
        print(
            f"  => mean pr_auc={summary['mean_pr_auc']:.4f} "
            f"roc_auc={summary['mean_roc_auc']:.4f}",
            flush=True,
        )
        results.append(summary)
        payloads.append(cv)
    best_idx = max(
        range(len(results)),
        key=lambda idx: (
            results[idx]["mean_pr_auc"],
            results[idx]["mean_roc_auc"],
        ),
    )
    return results, results[best_idx], payloads[best_idx]


def event_grouped_sensitivity(X: pd.DataFrame, y: pd.Series, event_groups, params: dict) -> dict:
    """5-fold grouped CV by sport_event to test unseen-event robustness."""
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=config.RANDOM_SEED
    )
    oof = np.zeros(len(y), dtype=float)
    fold_metrics = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y, event_groups)):
        model = build_binary_xgb(params, y.iloc[train_idx])
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = positive_proba(model, X.iloc[val_idx])
        oof[val_idx] = proba
        metrics = binary_metrics(y.iloc[val_idx], proba, 0.5)
        metrics["fold"] = fold
        fold_metrics.append(metrics)
        print(
            f"  event fold {fold + 1}/{N_SPLITS}: pr_auc={metrics['pr_auc']:.4f} "
            f"roc_auc={metrics['roc_auc']:.4f}",
            flush=True,
        )
    return {
        "fold_metrics": fold_metrics,
        "mean_pr_auc": float(np.mean([m["pr_auc"] for m in fold_metrics])),
        "mean_roc_auc": float(np.mean([m["roc_auc"] for m in fold_metrics])),
        "oof_metrics_at_0_5": binary_metrics(y, oof, 0.5),
    }


def cv_color_model(model_factory, X: pd.DataFrame, y: pd.Series, groups, name: str) -> dict:
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=config.RANDOM_SEED
    )
    labels = list(range(len(config.COLOR_CLASSES)))
    folds = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y, groups)):
        model = model_factory()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[val_idx])
        folds.append(
            {
                "fold": fold,
                "accuracy": float(accuracy_score(y.iloc[val_idx], pred)),
                "macro_f1": float(
                    f1_score(
                        y.iloc[val_idx], pred, labels=labels, average="macro", zero_division=0
                    )
                ),
            }
        )
        print(
            f"  color {name} fold {fold + 1}/{N_SPLITS}: "
            f"macro_f1={folds[-1]['macro_f1']:.4f}",
            flush=True,
        )
    return {
        "mean_accuracy": float(np.mean([f["accuracy"] for f in folds])),
        "mean_macro_f1": float(np.mean([f["macro_f1"] for f in folds])),
        "fold_metrics": folds,
    }


# ---------------------------------------------------------------------------
# W&B (optional; integrates later)
# ---------------------------------------------------------------------------
def _wandb():
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("wandb is not installed: pip install wandb") from exc
    return wandb


def _wandb_project() -> str:
    return os.getenv("WANDB_PROJECT_PREDICTION", config.WANDB_PROJECT_PREDICTION)


def _wandb_entity():
    return os.getenv("WANDB_ENTITY", config.WANDB_ENTITY)


def wandb_log_final(
    metrics: dict,
    artifact_config: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_proba: np.ndarray,
) -> None:
    """Log final prediction run, plots, and artifacts to W&B."""
    wandb = _wandb()
    run = wandb.init(
        project=_wandb_project(),
        entity=_wandb_entity(),
        job_type="prediction-final",
        tags=["prediction", "final"],
        config=artifact_config,
    )
    try:
        # Dataset lineage artifact.
        try:
            dataset_artifact = wandb.Artifact(
                config.WANDB_PREDICTION_DATASET_NAME,
                type="dataset",
                description="Athlete/event prediction table with pre-event features and targets.",
            )
            dataset_artifact.add_file(str(config.PROCESSED_PREDICTION_PATH))
            run.log_artifact(dataset_artifact, aliases=["latest"])
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: could not log dataset artifact: {exc}")

        flat_metrics = {
            "test_roc_auc": metrics["final_binary"]["test_at_tuned_threshold"]["roc_auc"],
            "test_pr_auc": metrics["final_binary"]["test_at_tuned_threshold"]["pr_auc"],
            "test_f1": metrics["final_binary"]["test_at_tuned_threshold"]["f1"],
            "test_balanced_accuracy": metrics["final_binary"]["test_at_tuned_threshold"]["balanced_accuracy"],
            "threshold": metrics["final_binary"]["threshold"],
            "baseline_logreg_pr_auc": metrics["baseline"]["logistic_regression"]["pr_auc"],
            "baseline_logreg_roc_auc": metrics["baseline"]["logistic_regression"]["roc_auc"],
            "color_test_macro_f1": metrics["color"]["selected_test"]["macro_f1"],
            "event_grouped_mean_pr_auc": metrics["event_grouped_sensitivity"]["mean_pr_auc"],
        }
        run.log(flat_metrics)

        # ROC and PR curves from test predictions.
        fpr, tpr, _ = roc_curve(y_test, test_proba)
        precision, recall, _ = precision_recall_curve(y_test, test_proba)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(fpr, tpr)
        axes[0].set_xlabel("False positive rate")
        axes[0].set_ylabel("True positive rate")
        axes[0].set_title("Test ROC curve")
        axes[1].plot(recall, precision)
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].set_title("Test PR curve")
        fig.tight_layout()
        run.log({"roc_pr_curves": wandb.Image(fig)})
        plt.close(fig)
        run.log({"test_metrics": wandb.Table(dataframe=pd.json_normalize(metrics["final_binary"]["test_at_tuned_threshold"]))})

        # SHAP explainability figures/tables (generated by run_training).
        shap_metrics = metrics.get("shap_explainability", {})
        if config.SHAP_GLOBAL_IMPORTANCE_PATH.exists():
            shap_table = pd.read_csv(config.SHAP_GLOBAL_IMPORTANCE_PATH)
            shap_table = shap_table.sort_values(
                "mean_abs_shap", ascending=False
            ).head(config.SHAP_TOP_N)
            run.log({"shap_global_importance": wandb.Table(dataframe=shap_table)})
        if config.SHAP_GLOBAL_PLOT_PATH.exists():
            run.log({"shap_global_plot": wandb.Image(str(config.SHAP_GLOBAL_PLOT_PATH))})
        if shap_metrics.get("top_groups"):
            run.log(
                {
                    "shap_grouped_importance": wandb.Table(
                        dataframe=pd.DataFrame(shap_metrics["top_groups"])
                    )
                }
            )

        artifact = wandb.Artifact(
            config.WANDB_PREDICTION_MODEL_NAME,
            type="model",
            description="Two-stage Paris 2024 medal predictor (XGBoost binary + color model).",
            metadata=artifact_config,
        )
        for path in [
            config.MODEL_PATH,
            config.MODEL_COLUMNS_PATH,
            config.COLOR_MODEL_PATH,
            config.PREDICTION_CONFIG_PATH,
            config.PREDICTION_DELEGATION_PATH,
            config.PREDICTION_METRICS_PATH,
            config.SHAP_GLOBAL_IMPORTANCE_PATH,
            config.SHAP_GLOBAL_PLOT_PATH,
        ]:
            if Path(path).exists():
                artifact.add_file(str(path))
        logged = run.log_artifact(artifact, aliases=["latest", "champion"])

        if config.WANDB_PREDICTION_REGISTRY_TARGET:
            try:
                logged.wait()
                run.link_artifact(logged, config.WANDB_PREDICTION_REGISTRY_TARGET)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"WARNING: could not link to registry "
                    f"{config.WANDB_PREDICTION_REGISTRY_TARGET!r}: {exc}"
                )
    finally:
        run.finish()


def wandb_sweep(n_runs: int = 10) -> None:
    """Run an optional W&B sweep over the XGBoost hyperparameter grid."""
    wandb = _wandb()
    df = data_pipeline.load_prediction_data()
    frame, X, y, _, _ = pf.prepare_training_data(df)
    train_idx, _ = make_athlete_holdout(frame, y)
    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]
    groups_train = frame[config.PREDICTION_GROUP_COLUMN].iloc[train_idx].to_numpy()

    sweep_config = {
        "method": "random",
        "metric": {"name": "cv_pr_auc", "goal": "maximize"},
        "parameters": {
            "max_depth": {"values": [3, 4, 5, 6]},
            "learning_rate": {"values": [0.03, 0.05, 0.1]},
            "n_estimators": {"values": [200, 300, 400]},
            "min_child_weight": {"values": [1, 3, 5]},
            "subsample": {"values": [0.7, 0.8, 1.0]},
            "colsample_bytree": {"values": [0.6, 0.8, 1.0]},
            "reg_lambda": {"values": [0.5, 1.0, 2.0]},
            "scale_pos_weight": {"values": ["auto"]},
        },
    }
    sweep_id = wandb.sweep(
        sweep_config, project=_wandb_project(), entity=_wandb_entity()
    )

    def job() -> None:
        run = wandb.init()
        try:
            params = {
                key: wandb.config[key]
                for key in sweep_config["parameters"]
            }
            cv = cv_binary_xgb(X_train, y_train, groups_train, params)
            wandb.log(
                {
                    "cv_pr_auc": cv["mean_pr_auc"],
                    "cv_roc_auc": cv["mean_roc_auc"],
                    "cv_f1_at_0_5": cv["mean_f1_at_0_5"],
                }
            )
        finally:
            run.finish()

    wandb.agent(
        sweep_id,
        function=job,
        project=_wandb_project(),
        entity=_wandb_entity(),
        count=n_runs,
    )


# ---------------------------------------------------------------------------
# Evaluation summary writer
# ---------------------------------------------------------------------------
def write_evaluation_summary(metrics: dict, path: Path) -> None:
    b = metrics["baseline"]
    f = metrics["final_binary"]
    c = metrics["color"]
    e = metrics["event_grouped_sensitivity"]
    lines = [
        "# Prediction Model Evaluation Summary",
        "",
        f"Generated: {metrics['generated_at_utc']}",
        "",
        "## Setup",
        "",
        f"- Rows modelled: {metrics['dataset']['rows_modelled']:,} "
        f"(dropped incomplete: {metrics['dataset']['dropped_incomplete_rows']})",
        f"- Binary target: `medaled` (positive rate "
        f"{metrics['dataset']['positive_rate']:.4f})",
        f"- Athlete-grouped holdout: {metrics['split']['train_rows']:,} train / "
        f"{metrics['split']['test_rows']:,} test athletes-grouped rows",
        f"- Tuning: {N_SPLITS}-fold StratifiedGroupKFold by `athlete_code`",
        f"- Final binary threshold (tuned on OOF F1): **{f['threshold']:.4f}**",
        "",
        "## Binary medal model — baseline vs final",
        "",
        "| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 | Balanced Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in [
        ("Dummy (prior)", b["dummy"]),
        ("LogisticRegression", b["logistic_regression"]),
        ("XGBoost (test @ 0.5)", f["test_at_0_5"]),
        (f"XGBoost (test @ {f['threshold']:.3f})", f["test_at_tuned_threshold"]),
    ]:
        lines.append(
            f"| {name} | {m['threshold']:.3f} | {m['roc_auc']:.4f} | "
            f"{m['pr_auc']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['balanced_accuracy']:.4f} |"
        )
    lines += [
        "",
        "Confusion matrix (XGBoost @ tuned threshold; [[TN, FP], [FN, TP]]):",
        f"`{f['test_at_tuned_threshold']['confusion_matrix']}`",
        "",
        "## Medal color model (two-stage, second stage on medaled rows)",
        "",
        "| Model | Accuracy (test) | Macro-F1 (test) | CV Macro-F1 (train) |",
        "|---|---:|---:|---:|",
        f"| Dummy (prior) | {c['dummy']['accuracy']:.4f} | {c['dummy']['macro_f1']:.4f} | — |",
        f"| LogisticRegression | {c['logistic_regression']['test']['accuracy']:.4f} | "
        f"{c['logistic_regression']['test']['macro_f1']:.4f} | "
        f"{c['logistic_regression']['cv']['mean_macro_f1']:.4f} |",
        f"| XGBoost | {c['xgboost']['test']['accuracy']:.4f} | "
        f"{c['xgboost']['test']['macro_f1']:.4f} | "
        f"{c['xgboost']['cv']['mean_macro_f1']:.4f} |",
        "",
        f"Selected color model: **{c['selected_model']}** (highest grouped CV macro-F1).",
        f"Test per-class metrics ({c['selected_model']}):",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, values in c["selected_test"]["per_class"].items():
        lines.append(
            f"| {label} | {values['precision']:.4f} | {values['recall']:.4f} | "
            f"{values['f1']:.4f} | {values['support']} |"
        )
    lines += [
        "",
        "## Event-grouped sensitivity check",
        "",
        f"- 5-fold StratifiedGroupKFold by `sport_event` (unseen events): "
        f"mean PR-AUC **{e['mean_pr_auc']:.4f}**, mean ROC-AUC "
        f"**{e['mean_roc_auc']:.4f}**",
        f"- OOF @0.5: PR-AUC {e['oof_metrics_at_0_5']['pr_auc']:.4f}, "
        f"ROC-AUC {e['oof_metrics_at_0_5']['roc_auc']:.4f}",
        "",
    ]
    shap = metrics.get("shap_explainability")
    if shap:
        lines += [
            "## SHAP explainability (global)",
            "",
            f"- Explainer: `{shap['explainer']}` on {shap['n_samples']:,} test rows; "
            f"base value {shap['base_value']:.4f}; "
            f"{shap['n_features']} transformed features.",
            "- Full table: `models/shap_global_importance.csv`; "
            "plot: `docs/shap_global_importance.png`.",
            "",
            "Top transformed features by mean absolute SHAP value:",
            "",
            "| Rank | Feature | Group | Mean abs SHAP |",
            "|---:|---|---|---:|",
        ]
        for rank, row in enumerate(shap["top_features"], start=1):
            lines.append(
                f"| {rank} | {row['readable_feature']} | {row['feature_group']} | "
                f"{row['mean_abs_shap']:.4f} |"
            )
        lines += [
            "",
            "Top grouped raw features (sum of mean abs SHAP across encoded columns):",
            "",
            "| Rank | Feature group | Grouped mean abs SHAP | Encoded columns |",
            "|---:|---|---:|---:|",
        ]
        for rank, row in enumerate(shap["top_groups"], start=1):
            lines.append(
                f"| {rank} | {row['readable_feature']} | "
                f"{row['mean_abs_shap']:.4f} | {row['n_columns']} |"
            )
        lines.append("")
    lines += [
        "## Why this model",
        "",
        "- XGBoost was selected by highest mean grouped-CV PR-AUC on the training split; "
        "PR-AUC is the primary metric because only ~17% of athlete-event rows medal.",
        "- The decision threshold is tuned on out-of-fold predictions to maximize F1, "
        "rather than using an uncalibrated default of 0.5.",
        "- The color model is a separate 3-class stage trained only on medaled rows, "
        "so it does not distort the binary medal probability.",
        "- Features use pre-event athlete/event/delegation data only; all post-event "
        "result/medal fields are excluded by contract and assertions.",
        "",
        "## Known limitations",
        "",
        "- Paris 2024 only; no historical seasons, so cross-Games generalization is untested.",
        "- Height is missing for 60.0% of rows and mostly available for certain sports; "
        "weight was dropped (97.7% missing, only Rugby Sevens).",
        "- Team medals are repeated across roster athletes.",
        "- Random forest/boosting associations are not causal and must not be used for "
        "real team-selection decisions.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main local training workflow
# ---------------------------------------------------------------------------
def run_training(log_to_wandb: bool = False) -> dict:
    df = data_pipeline.load_prediction_data()
    pf.validate_prediction_base(df)

    frame, X, y, _, _ = pf.prepare_training_data(df)
    split_info = {
        "rows_modelled": int(len(frame)),
        "dropped_incomplete_rows": int(len(df) - len(frame)),
        "positive_rate": float(y.mean()),
    }
    print(
        f"Modelled rows: {len(frame):,} (dropped {len(df) - len(frame)} incomplete); "
        f"positive rate={y.mean():.4f}",
        flush=True,
    )

    train_idx, test_idx = make_athlete_holdout(frame, y)
    train_frame = frame.iloc[train_idx].reset_index(drop=True)
    test_frame = frame.iloc[test_idx].reset_index(drop=True)
    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)

    split_meta = {
        "strategy": "athlete-grouped StratifiedGroupKFold holdout (fold 0, ~80/20)",
        "seed": config.RANDOM_SEED,
        "test_size": config.TEST_SIZE,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_athletes": int(train_frame[config.PREDICTION_GROUP_COLUMN].nunique()),
        "test_athletes": int(test_frame[config.PREDICTION_GROUP_COLUMN].nunique()),
        "test_positive_rate": float(y_test.mean()),
        "event_groups": int(train_frame["sport_event"].nunique()),
    }
    print(
        f"Split: {len(train_idx):,} train / {len(test_idx):,} test | "
        f"test positive rate={y_test.mean():.4f}",
        flush=True,
    )

    # --- Baselined binary models ---
    print("--- baseline: DummyClassifier", flush=True)
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)
    dummy_proba = positive_proba(dummy, X_test)
    dummy_metrics = binary_metrics(y_test, dummy_proba, 0.5)

    print("--- baseline: LogisticRegression", flush=True)
    logreg = build_binary_logreg()
    logreg.fit(X_train, y_train)
    logreg_proba = positive_proba(logreg, X_test)
    logreg_metrics = binary_metrics(y_test, logreg_proba, 0.5)

    # --- Tune XGBoost on grouped CV ---
    groups_train = train_frame[config.PREDICTION_GROUP_COLUMN].to_numpy()
    tuning_results, best, best_cv_metrics = tune_binary_xgb(
        X_train, y_train, groups_train
    )
    best_params = best["params"]
    best_oof_proba = best_cv_metrics["oof_proba"]

    threshold, oof_f1_at_threshold = tune_threshold(y_train, best_oof_proba)
    oof_metrics = binary_metrics(y_train, best_oof_proba, threshold)
    print(f"Tuned threshold={threshold:.4f} (OOF F1={oof_f1_at_threshold:.4f})", flush=True)

    # --- Final binary model on full training split ---
    print("--- fitting final binary XGBoost", flush=True)
    final_binary = build_binary_xgb(best_params, y_train)
    final_binary.fit(X_train, y_train)
    test_proba = positive_proba(final_binary, X_test)
    test_metrics_05 = binary_metrics(y_test, test_proba, 0.5)
    test_metrics_tuned = binary_metrics(y_test, test_proba, threshold)
    print(
        f"Final test: PR-AUC={test_metrics_tuned['pr_auc']:.4f} "
        f"ROC-AUC={test_metrics_tuned['roc_auc']:.4f} "
        f"F1@tuned={test_metrics_tuned['f1']:.4f}",
        flush=True,
    )

    # --- Two-stage color model ---
    print("--- color model stage", flush=True)
    medal_train_mask = y_train.eq(1)
    medal_test_mask = y_test.eq(1)
    Xc_train = X_train.loc[medal_train_mask].reset_index(drop=True)
    yc_train = train_frame.loc[medal_train_mask, config.COLOR_TARGET_COLUMN].reset_index(drop=True)
    groups_color = train_frame.loc[medal_train_mask, config.PREDICTION_GROUP_COLUMN].reset_index(drop=True).to_numpy()
    Xc_test = X_test.loc[medal_test_mask].reset_index(drop=True)
    yc_test_names = test_frame.loc[medal_test_mask, config.COLOR_TARGET_COLUMN].reset_index(drop=True)

    yc_train_int = yc_train.map(COLOR_TO_INT).astype(int)
    yc_test_int = yc_test_names.map(COLOR_TO_INT).astype(int)

    dummy_color = DummyClassifier(strategy="prior")
    dummy_color.fit(Xc_train, yc_train_int)
    dummy_color_pred = dummy_color.predict(Xc_test)
    dummy_color_metrics = multiclass_metrics(
        [INT_TO_COLOR[i] for i in yc_test_int],
        [INT_TO_COLOR[i] for i in dummy_color_pred],
        config.COLOR_CLASSES,
    )

    print("  color baseline: LogisticRegression CV", flush=True)
    color_logreg_cv = cv_color_model(
        build_color_logreg, Xc_train, yc_train_int, groups_color, "logistic_regression"
    )
    color_logreg = build_color_logreg()
    color_logreg.fit(Xc_train, yc_train_int)
    color_logreg_pred = color_logreg.predict(Xc_test)
    color_logreg_metrics = multiclass_metrics(
        [INT_TO_COLOR[i] for i in yc_test_int],
        [INT_TO_COLOR[i] for i in color_logreg_pred],
        config.COLOR_CLASSES,
    )

    print("  color candidate: XGBoost CV", flush=True)
    color_xgb_cv = cv_color_model(
        build_color_xgb, Xc_train, yc_train_int, groups_color, "xgboost"
    )
    color_xgb = build_color_xgb()
    color_xgb.fit(Xc_train, yc_train_int)
    color_xgb_pred = color_xgb.predict(Xc_test)
    color_xgb_metrics = multiclass_metrics(
        [INT_TO_COLOR[i] for i in yc_test_int],
        [INT_TO_COLOR[i] for i in color_xgb_pred],
        config.COLOR_CLASSES,
    )

    color_candidates = {
        "logistic_regression": {
            "cv": color_logreg_cv,
            "test": color_logreg_metrics,
            "model": color_logreg,
        },
        "xgboost": {"cv": color_xgb_cv, "test": color_xgb_metrics, "model": color_xgb},
    }
    selected_color_name = max(
        color_candidates,
        key=lambda name: (
            color_candidates[name]["cv"]["mean_macro_f1"],
            color_candidates[name]["cv"]["mean_accuracy"],
        ),
    )
    selected_color_model = color_candidates[selected_color_name]["model"]
    selected_color_test = color_candidates[selected_color_name]["test"]
    print(
        f"  selected color model: {selected_color_name} "
        f"(test macro-F1={selected_color_test['macro_f1']:.4f})",
        flush=True,
    )

    # --- Event-grouped sensitivity check ---
    print("--- event-grouped sensitivity check", flush=True)
    event_groups = frame["sport_event"].to_numpy()
    event_sensitivity = event_grouped_sensitivity(X, y, event_groups, best_params)

    # --- Save artifacts ---
    resolved_params = resolve_xgb_params(best_params, y_train)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_binary, config.MODEL_PATH)
    joblib.dump(list(config.PREDICTION_FEATURES), config.MODEL_COLUMNS_PATH)
    joblib.dump(selected_color_model, config.COLOR_MODEL_PATH)

    delegation_profile = pf.build_delegation_profile(frame)
    delegation_profile.to_csv(config.PREDICTION_DELEGATION_PATH, index=False)

    # --- Global SHAP explainability ---
    print("--- global SHAP explainability", flush=True)
    shap_global = ex.global_explanation(
        final_binary,
        X_test,
        max_samples=config.SHAP_MAX_SAMPLES,
        random_state=config.RANDOM_SEED,
    )
    shap_global["table"].to_csv(config.SHAP_GLOBAL_IMPORTANCE_PATH, index=False)
    shap_fig = ex.plot_global_bar(shap_global, top_n=config.SHAP_TOP_N)
    config.SHAP_GLOBAL_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    shap_fig.savefig(config.SHAP_GLOBAL_PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(shap_fig)
    print(
        "  explainer="
        f"{shap_global['explainer']} on {shap_global['n_samples']} rows; "
        f"top feature={shap_global['table'].iloc[0]['readable_feature']} "
        f"(mean |SHAP|={shap_global['table'].iloc[0]['mean_abs_shap']:.4f})",
        flush=True,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metrics = {
        "generated_at_utc": timestamp,
        "dataset": {
            **split_info,
            "base_rows": int(len(df)),
            "base_columns": int(df.shape[1]),
            "unique_athletes": int(df[config.PREDICTION_GROUP_COLUMN].nunique()),
        },
        "split": split_meta,
        "baseline": {
            "dummy": dummy_metrics,
            "logistic_regression": logreg_metrics,
        },
        "tuning": {
            "grid": XGB_GRID,
            "results": [
                {
                    "params": r["params"],
                    "mean_pr_auc": r["mean_pr_auc"],
                    "mean_roc_auc": r["mean_roc_auc"],
                    "mean_f1_at_0_5": r["mean_f1_at_0_5"],
                }
                for r in tuning_results
            ],
            "selected_params": best_params,
        },
        "final_binary": {
            "model": "xgboost",
            "params": resolved_params,
            "threshold": threshold,
            "oof_metrics_at_tuned_threshold": oof_metrics,
            "test_at_0_5": test_metrics_05,
            "test_at_tuned_threshold": test_metrics_tuned,
        },
        "color": {
            "strategy": "two-stage: train 3-class color model only on medaled rows",
            "dummy": dummy_color_metrics,
            "logistic_regression": {
                "cv": color_logreg_cv,
                "test": color_logreg_metrics,
            },
            "xgboost": {
                "cv": color_xgb_cv,
                "test": color_xgb_metrics,
            },
            "selected_model": selected_color_name,
            "selected_test": selected_color_test,
        },
        "event_grouped_sensitivity": event_sensitivity,
        "shap_explainability": {
            "explainer": shap_global["explainer"],
            "n_samples": shap_global["n_samples"],
            "max_samples": config.SHAP_MAX_SAMPLES,
            "n_features": shap_global["n_features"],
            "base_value": shap_global["base_value"],
            "top_features": shap_global["table"].head(config.SHAP_TOP_N).to_dict(
                orient="records"
            ),
            "top_groups": shap_global["grouped_table"].head(10).to_dict(
                orient="records"
            ),
        },
    }
    metrics = _clean(metrics)
    with config.PREDICTION_METRICS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    artifact_config = _clean(
        {
            "model_name": config.WANDB_PREDICTION_MODEL_NAME,
            "binary_model": "xgboost",
            "binary_params": resolved_params,
            "threshold": threshold,
            "color_model": selected_color_name,
            "color_model_name": config.WANDB_PREDICTION_COLOR_MODEL_NAME,
            "color_classes": config.COLOR_CLASSES,
            "feature_columns": config.PREDICTION_FEATURES,
            "numeric_features": config.PREDICTION_NUMERIC_FEATURES,
            "categorical_features": config.PREDICTION_CATEGORICAL_FEATURES,
            "height_group_columns": config.PREDICTION_HEIGHT_GROUP_COLUMNS,
            "delegation_profile_path": str(
                config.PREDICTION_DELEGATION_PATH.relative_to(config.PROJECT_ROOT)
            ),
            "shap_global_importance_path": str(
                config.SHAP_GLOBAL_IMPORTANCE_PATH.relative_to(config.PROJECT_ROOT)
            ),
            "shap_global_plot_path": str(
                config.SHAP_GLOBAL_PLOT_PATH.relative_to(config.PROJECT_ROOT)
            ),
            "random_seed": config.RANDOM_SEED,
            "split": split_meta,
            "trained_at_utc": timestamp,
        }
    )
    with config.PREDICTION_CONFIG_PATH.open("w", encoding="utf-8") as handle:
        json.dump(artifact_config, handle, indent=2)

    write_evaluation_summary(metrics, config.PREDICTION_EVALUATION_PATH)

    print("Saved artifacts:", flush=True)
    for path in [
        config.MODEL_PATH,
        config.MODEL_COLUMNS_PATH,
        config.COLOR_MODEL_PATH,
        config.PREDICTION_CONFIG_PATH,
        config.PREDICTION_DELEGATION_PATH,
        config.PREDICTION_METRICS_PATH,
        config.PREDICTION_EVALUATION_PATH,
        config.SHAP_GLOBAL_IMPORTANCE_PATH,
        config.SHAP_GLOBAL_PLOT_PATH,
    ]:
        print(f"  {path}", flush=True)

    if log_to_wandb:
        wandb_log_final(metrics, artifact_config, X_test, y_test, test_proba)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", action="store_true", help="run local training (default)")
    parser.add_argument(
        "--wandb", action="store_true", help="log the final local run to W&B"
    )
    parser.add_argument(
        "--wandb-sweep", action="store_true", help="run the optional W&B hyperparameter sweep"
    )
    parser.add_argument("--n-runs", type=int, default=10, help="agents for --wandb-sweep")
    args = parser.parse_args()

    if args.wandb_sweep:
        wandb_sweep(n_runs=args.n_runs)
        return

    run_training(log_to_wandb=args.wandb)


if __name__ == "__main__":
    main()
