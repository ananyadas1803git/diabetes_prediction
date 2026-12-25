#!/usr/bin/env python3
"""Fair, leakage-safe comparison of project TSO-HBA, Optuna, and default XGBoost.

Run from the repository root: python scripts/compare_tso_hba.py
The search objective and every configuration choice use train/validation only.
Test probabilities are not requested until the fixed configurations and
validation thresholds have been saved to the run manifest.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost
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

from src.optimization.optuna_optimizer import OptunaXGBoostOptimizer
from src.optimization.tso_hba import TSOHBAOptimizer
from src.preprocessing.preprocessor import DataPreprocessor
from src.utils.config import load_config
from src.utils.seed import set_seed


def choose_f1_threshold(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y, probability)
    if not len(thresholds):
        raise ValueError("Validation probabilities have no decision thresholds")
    denom = precision[:-1] + recall[:-1]
    values = np.divide(2 * precision[:-1] * recall[:-1], denom,
                       out=np.zeros_like(denom), where=denom != 0)
    index = int(np.argmax(values))
    return float(thresholds[index]), float(values[index])


def metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float | int]:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1_score": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc_average_precision": float(average_precision_score(y, probability)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def canonical(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"), allow_nan=False)


def main() -> None:
    config = load_config(str(REPO_ROOT / "config.yaml"))
    seed = int(config["data"]["random_state"])
    set_seed(seed)
    logger = logging.getLogger("tso_hba_comparison")
    logger.setLevel(logging.WARNING)

    prep = DataPreprocessor(config, logger)
    X_train, X_val, X_test, y_train, y_val, y_test, train_df, val_df, test_df = prep.preprocess(
        str(REPO_ROOT / config["data"]["raw_path"])
    )
    source_split = json.loads((REPO_ROOT / config["data"]["split_manifest_path"]).read_text())
    if prep.split_manifest["dataset_sha256"] != source_split["dataset_sha256"]:
        raise RuntimeError("Recomputed dataset hash differs from the saved split manifest")
    if prep.split_manifest["cross_partition_duplicate_groups"] != {
        "train_validation": 0, "train_test": 0, "validation_test": 0
    }:
        raise RuntimeError("Cross-partition duplicate predictor groups were detected")

    # No augmentation or resampling here: both searches see identical original
    # train/validation rows. Class weighting is derived solely from y_train.
    benchmark = copy.deepcopy(config)
    opt = benchmark["optimization"]
    opt["objective_metric"] = "average_precision"
    opt["n_jobs"] = 1
    # Keep the project's search-space bounds and its documented 15 x 30
    # population schedule and 8-generation patience.
    max_evaluations = opt["population_size"] * (opt["max_iterations"] + 1)
    pos = int(np.sum(y_train == 1))
    neg = int(np.sum(y_train == 0))
    if not pos or not neg:
        raise ValueError("Training partition must contain both classes")
    scale_pos_weight = neg / pos

    fit_records: dict[str, list[dict[str, Any]]] = {"tso_hba": [], "optuna": []}
    default_params = {
        "objective": "binary:logistic", "eval_metric": "logloss",
        "random_state": seed, "scale_pos_weight": scale_pos_weight, "n_jobs": 1,
    }
    default_model = XGBClassifier(**default_params)
    start = time.perf_counter()
    default_model.fit(X_train, y_train)
    default_fit_seconds = time.perf_counter() - start
    default_val_probability = default_model.predict_proba(X_val)[:, 1]
    default_threshold, default_val_f1 = choose_f1_threshold(y_val, default_val_probability)
    default_val_ap = float(average_precision_score(y_val, default_val_probability))

    def record_tso(method):
        def tracked(solution, Xtr, ytr, Xv, yv):
            decoded = method.__self__._decode_solution(
                method.__self__._clip_to_search_space(np.asarray(solution, dtype=float).reshape(1, -1))[0]
            )
            begin = time.perf_counter()
            score = method(solution, Xtr, ytr, Xv, yv)
            fit_records["tso_hba"].append({
                "evaluation": len(fit_records["tso_hba"]) + 1,
                "parameters": decoded,
                "validation_average_precision": float(score),
                "duration_seconds": time.perf_counter() - begin,
                # The existing optimizer converts exceptions to 0.0; retain
                # the original error signal in this benchmark's audit record.
                "error_suspected": bool(score == 0.0),
            })
            return score
        return tracked

    tso = TSOHBAOptimizer(benchmark, logger)
    tso._evaluate_fitness = record_tso(tso._evaluate_fitness)
    set_seed(seed)
    start = time.perf_counter()
    tso_params = tso.optimize(X_train, y_train, X_val, y_val)
    tso_search_seconds = time.perf_counter() - start
    tso_score = float(tso.best_fitness)
    tso_fit_count = len(fit_records["tso_hba"])
    tso_counts: dict[str, int] = {}
    for record in fit_records["tso_hba"]:
        key = canonical(record["parameters"])
        tso_counts[key] = tso_counts.get(key, 0) + 1
    tso_unique = len(tso_counts)
    tso_params = {**tso_params, "scale_pos_weight": scale_pos_weight,
                  "random_state": seed, "n_jobs": 1, "eval_metric": "logloss",
                  "objective": "binary:logistic"}
    tso_model = XGBClassifier(**tso_params)
    start = time.perf_counter()
    tso_model.fit(X_train, y_train)
    tso_refit_seconds = time.perf_counter() - start
    tso_val_probability = tso_model.predict_proba(X_val)[:, 1]
    tso_threshold, tso_val_f1 = choose_f1_threshold(y_val, tso_val_probability)
    tso_val_ap = float(average_precision_score(y_val, tso_val_probability))

    # Match Optuna's number of complete candidate fits to the TSO-HBA fit
    # count, including repeated TSO candidates, so both pay the same fit budget.
    if tso_fit_count < 1:
        raise RuntimeError("TSO-HBA performed no candidate evaluations")
    benchmark["optimization"]["optuna_trials"] = tso_fit_count
    optuna = OptunaXGBoostOptimizer(benchmark, logger)
    original_objective = optuna._objective

    def tracked_objective(trial, Xtr, ytr, Xv, yv):
        parameters = optuna._suggest_parameters(trial)
        begin = time.perf_counter()
        try:
            score = original_objective(trial, Xtr, ytr, Xv, yv)
            error = ""
        except Exception:
            score = float("nan")
            error = traceback.format_exc()
            raise
        finally:
            fit_records["optuna"].append({
                "evaluation": trial.number + 1,
                "parameters": parameters,
                "validation_average_precision": float(score),
                "duration_seconds": time.perf_counter() - begin,
                "error": error,
            })
        return score

    optuna._objective = tracked_objective
    start = time.perf_counter()
    optuna_params = optuna.optimize(X_train, y_train, X_val, y_val)
    optuna_search_seconds = time.perf_counter() - start
    optuna_score = float(max(r["validation_average_precision"] for r in fit_records["optuna"]))
    optuna_counts: dict[str, int] = {}
    for record in fit_records["optuna"]:
        key = canonical({k: record["parameters"][k] for k in config["optimization"]["search_space"]})
        optuna_counts[key] = optuna_counts.get(key, 0) + 1
    optuna_unique = len(optuna_counts)
    optuna_model = XGBClassifier(**optuna_params)
    start = time.perf_counter()
    optuna_model.fit(X_train, y_train)
    optuna_refit_seconds = time.perf_counter() - start
    optuna_val_probability = optuna_model.predict_proba(X_val)[:, 1]
    optuna_threshold, optuna_val_f1 = choose_f1_threshold(y_val, optuna_val_probability)
    optuna_val_ap = float(average_precision_score(y_val, optuna_val_probability))

    run_dir = REPO_ROOT / "results/diabetes_binary/tso_hba_audit"
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "comparison_configuration.json"
    manifest_path = run_dir / "run_manifest.json"
    csv_path = run_dir / "test_metrics.csv"
    evaluation_path = run_dir / "candidate_evaluations.json"
    fixed = {
        "default_xgboost": {"parameters": default_params, "validation_average_precision": default_val_ap,
                            "validation_threshold": default_threshold, "validation_f1": default_val_f1},
        "project_tso_hba": {"parameters": tso_params, "validation_average_precision": tso_val_ap,
                            "validation_threshold": tso_threshold, "validation_f1": tso_val_f1},
        "optuna_tpe": {"parameters": optuna_params, "validation_average_precision": optuna_val_ap,
                       "validation_threshold": optuna_threshold, "validation_f1": optuna_val_f1},
    }
    config_path.write_text(json.dumps(fixed, indent=2, allow_nan=False) + "\n")
    evaluation_path.write_text(json.dumps(fit_records, indent=2, allow_nan=False) + "\n")
    manifest = {
        "status": "configurations_fixed_test_pending",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": config["data"]["raw_path"],
        "dataset_sha256": prep.split_manifest["dataset_sha256"],
        "target": config["data"]["target_column"],
        "split_manifest": config["data"]["split_manifest_path"],
        "split_procedure": prep.split_manifest,
        "partition_rows": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "positive_prevalence": {"train": float(np.mean(y_train)), "validation": float(np.mean(y_val)),
                                "test": float(np.mean(y_test))},
        "preprocessing": "Shared DataPreprocessor: medians and StandardScaler fit on train; feature engineering is deterministic; same features and rows for all models.",
        "augmentation": "None. Candidate fits use original training rows only; validation and test remain real.",
        "imbalance_handling": f"XGBoost scale_pos_weight={scale_pos_weight:.12g}, calculated from y_train only.",
        "objective": "Maximize sklearn average_precision (validation PR-AUC/AP); choose final classification threshold separately by maximum validation positive-class F1; first maximum retained.",
        "random_seed": seed,
        "thread_budget": "n_jobs=1 for every XGBoost candidate and final fit.",
        "search_space": config["optimization"]["search_space"],
        "project_tso_hba": {
            "population_size": opt["population_size"], "max_iterations": opt["max_iterations"],
            "early_stopping_rounds": opt["early_stopping_rounds"],
            "nominal_max_candidate_fits": max_evaluations,
            "actual_candidate_fits": tso_fit_count, "unique_decoded_candidates": tso_unique,
            "repeated_candidate_fits": tso_fit_count - tso_unique,
            "stopping": "At max_iterations or after early_stopping_rounds consecutive generations without a new global best.",
            "iterations_run": len(tso.phase_history), "phase_history": tso.phase_history,
            "phase_counts": {"tso": tso.phase_history.count("tso"), "hba": tso.phase_history.count("hba")},
            "search_wall_seconds": tso_search_seconds,
            "candidate_fit_seconds": sum(r["duration_seconds"] for r in fit_records["tso_hba"]),
            "final_train_fit_seconds": tso_refit_seconds,
            "best_validation_average_precision": tso_score,
        },
        "optuna_tpe": {
            "sampler": "Optuna TPESampler", "trials": len(fit_records["optuna"]),
            "actual_candidate_fits": len(fit_records["optuna"]), "unique_decoded_candidates": optuna_unique,
            "repeated_candidate_fits": len(fit_records["optuna"]) - optuna_unique,
            "stopping": "Fixed trial count equal to TSO-HBA actual candidate-fit count.",
            "search_wall_seconds": optuna_search_seconds,
            "candidate_fit_seconds": sum(r["duration_seconds"] for r in fit_records["optuna"]),
            "final_train_fit_seconds": optuna_refit_seconds,
            "best_validation_average_precision": optuna_score,
        },
        "default_xgboost": {
            "parameters": default_params, "search_candidate_fits": 0,
            "final_train_fit_seconds": default_fit_seconds,
            "validation_average_precision": default_val_ap,
        },
        "candidate_evaluations": str(evaluation_path.relative_to(REPO_ROOT)),
        "fixed_configurations": str(config_path.relative_to(REPO_ROOT)),
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__},
        "test_metrics": str(csv_path.relative_to(REPO_ROOT)),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")

    # Test set first used here, after saving selected configs and thresholds.
    rows = []
    for name, model, threshold, val_ap, search_seconds in (
        ("default_xgboost", default_model, default_threshold, default_val_ap, 0.0),
        ("project_tso_hba", tso_model, tso_threshold, tso_val_ap, tso_search_seconds),
        ("optuna_tpe", optuna_model, optuna_threshold, optuna_val_ap, optuna_search_seconds),
    ):
        row: dict[str, Any] = {
            "model": name, "status": "evaluated", "validation_average_precision": val_ap,
            "validation_f1_selected_threshold": threshold, "search_runtime_seconds": search_seconds,
            "test_positive_prevalence": float(np.mean(y_test)),
        }
        try:
            test_probability = model.predict_proba(X_test)[:, 1]
            row.update(metrics(y_test, test_probability, threshold))
        except Exception:
            row["status"] = "failed"
            row["error"] = traceback.format_exc()
        rows.append(row)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    manifest["status"] = "complete" if all(row["status"] == "evaluated" for row in rows) else "completed_with_failures"
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Configuration: {config_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Candidate log: {evaluation_path}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
