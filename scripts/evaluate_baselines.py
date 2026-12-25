#!/usr/bin/env python3
"""Evaluate fixed baseline models with validation-selected thresholds.

Run from the repository root with:
    python scripts/evaluate_baselines.py

Preprocessing and group-stratified partitions come from DataPreprocessor. The
estimators are fitted only on the training partition. Each decision threshold
is selected on validation data before any test predictions are made.
"""

from __future__ import annotations

import json
import logging
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.preprocessor import DataPreprocessor
from src.utils.config import load_config
from src.utils.seed import set_seed


def select_f1_threshold(y_true: np.ndarray, positive_probability: np.ndarray) -> tuple[float, float]:
    """Choose the validation threshold with maximum positive-class F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, positive_probability)
    if thresholds.size == 0:
        raise ValueError("Validation predictions do not provide any decision thresholds")
    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    best_index = int(np.argmax(f1_values))
    return float(thresholds[best_index]), float(f1_values[best_index])


def build_models(seed: int, y_train: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    positive_count = int(np.sum(y_train == 1))
    negative_count = int(np.sum(y_train == 0))
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Training partition must contain both target classes")

    configs = {
        "logistic_regression": {
            "estimator": "sklearn.linear_model.LogisticRegression",
            "solver": "lbfgs",
            "max_iter": 1000,
            "class_weight": "balanced",
            "random_state": seed,
        },
        "random_forest": {
            "estimator": "sklearn.ensemble.RandomForestClassifier",
            "n_estimators": 200,
            "class_weight": "balanced",
            "random_state": seed,
            "n_jobs": -1,
        },
        "default_xgboost": {
            "estimator": "xgboost.XGBClassifier",
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": seed,
            "scale_pos_weight": negative_count / positive_count,
            "n_jobs": -1,
            "remaining_model_parameters": "XGBClassifier library defaults",
        },
    }
    models = {
        "logistic_regression": LogisticRegression(
            solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "default_xgboost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            scale_pos_weight=negative_count / positive_count,
            n_jobs=-1,
        ),
    }
    return models, configs


def test_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float | int]:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1_score": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc_average_precision": float(average_precision_score(y_true, probability)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "specificity": specificity,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    config_path = REPO_ROOT / "config.yaml"
    config = load_config(str(config_path))
    seed = int(config["data"]["random_state"])
    set_seed(seed)
    logger = logging.getLogger("baseline_evaluation")
    logger.setLevel(logging.INFO)

    preprocessor = DataPreprocessor(config, logger)
    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        train_df,
        validation_df,
        test_df,
    ) = preprocessor.preprocess(config["data"]["raw_path"])

    models, model_configs = build_models(seed, y_train)
    validation_thresholds: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, Any] = {}
    model_errors: dict[str, str] = {}

    # Finish all fitting and validation-based threshold selection first.
    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            validation_probability = model.predict_proba(X_validation)[:, 1]
            threshold, validation_f1 = select_f1_threshold(y_validation, validation_probability)
            fitted_models[name] = model
            validation_thresholds[name] = {
                "threshold": threshold,
                "validation_f1_at_threshold": validation_f1,
            }
        except Exception:
            model_errors[name] = traceback.format_exc()

    output_dir = REPO_ROOT / config["evaluation"].get("plots_path", "results/diabetes_binary")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "baseline_evaluation_manifest.json"
    csv_path = output_dir / "baseline_metrics.csv"

    manifest: dict[str, Any] = {
        "status": "validation_complete_test_pending",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": config["data"]["raw_path"],
        "target": config["data"]["target_column"],
        "split_manifest": config["data"].get("split_manifest_path"),
        "split_method_and_duplicate_procedure": (preprocessor.split_manifest or {}),
        "random_seed": seed,
        "seeded_libraries": ["python random", "NumPy", "PyTorch if installed", "scikit-learn estimators", "XGBoost"],
        "partition_rows": {
            "train": len(train_df),
            "validation": len(validation_df),
            "test": len(test_df),
        },
        "positive_class_prevalence": {
            "train": float(np.mean(y_train == 1)),
            "validation": float(np.mean(y_validation == 1)),
            "test": float(np.mean(y_test == 1)),
        },
        "preprocessing": {
            "description": "Corrected DataPreprocessor; train-fitted median imputation and StandardScaler are reused for validation/test",
            "synthetic_augmentation": "Not used for this baseline comparison; all estimators receive the same original training rows",
        },
        "imbalance_handling": {
            "logistic_regression": "class_weight=balanced, computed from training labels",
            "random_forest": "class_weight=balanced, computed from training labels",
            "default_xgboost": "scale_pos_weight = training negatives / training positives",
        },
        "model_configurations": model_configs,
        "validation_selection": {
            "method": "Choose each model's probability threshold maximizing positive-class F1 on validation data; first maximum is retained on ties",
            "fixed_thresholds": validation_thresholds,
        },
        "test_procedure": "After all thresholds/configurations were fixed, predict the test partition once per successful model; no test-based model or threshold selection",
        "metric_definitions": {
            "pr_auc_average_precision": "sklearn average_precision_score",
            "specificity": "TN / (TN + FP)",
            "confusion_matrix_column_order": ["tn", "fp", "fn", "tp"],
        },
        "software_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "model_errors": model_errors,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")

    # Test predictions are deliberately delayed until all validation choices are saved.
    rows: list[dict[str, Any]] = []
    for name in models:
        row: dict[str, Any] = {
            "model": name,
            "status": "failed" if name in model_errors else "evaluated",
            "validation_threshold": validation_thresholds.get(name, {}).get("threshold"),
            "validation_f1_at_threshold": validation_thresholds.get(name, {}).get("validation_f1_at_threshold"),
            "n_train": len(y_train),
            "n_validation": len(y_validation),
            "n_test": len(y_test),
            "positive_prevalence_train": float(np.mean(y_train == 1)),
            "positive_prevalence_validation": float(np.mean(y_validation == 1)),
            "positive_prevalence_test": float(np.mean(y_test == 1)),
        }
        if name in model_errors:
            row["error"] = model_errors[name]
        else:
            try:
                probability = fitted_models[name].predict_proba(X_test)[:, 1]
                row.update(test_metrics(y_test, probability, validation_thresholds[name]["threshold"]))
                row["error"] = ""
            except Exception:
                row["status"] = "failed"
                row["error"] = traceback.format_exc()
                manifest["model_errors"][name] = row["error"]
        rows.append(row)

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    manifest["status"] = "complete" if all(row["status"] == "evaluated" for row in rows) else "completed_with_failures"
    manifest["results_csv"] = str(csv_path.relative_to(REPO_ROOT))
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Metrics CSV: {csv_path}")
    print(f"Run manifest: {manifest_path}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
