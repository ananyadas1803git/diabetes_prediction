#!/usr/bin/env python3
"""Evaluate the repository's existing continuous DDPM augmentation on BRFSS.

Run from the repository root with:
    python scripts/evaluate_diffusion_augmentation.py

This intentionally calls the project's current TabularDiffusion class. That
class is a continuous Gaussian DDPM, not a mixed-type TabDDPM implementation.
Generated features are inverse-scaled, projected onto documented BRFSS
domains, and deterministic derived features are recomputed before use.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/diabetes_prediction_mplconfig")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_baselines import test_metrics
from src.evaluation.calibration import compute_calibration_metrics
from src.evaluation.statistical_tests import delong_test, mcnemar_test, paired_bootstrap_test
from src.evaluation.synthetic_fidelity import (
    check_brfss_domain_consistency,
    classifier_two_sample_test,
    distance_to_closest_record,
    evaluate_tstr_utility,
)
from src.preprocessing.preprocessor import DataPreprocessor
from src.utils.config import load_config


BINARY_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
]
ALLOWED_CATEGORIES = {
    "GenHlth": list(range(1, 6)),
    "Age": list(range(1, 14)),
    "Education": list(range(1, 7)),
    "Income": list(range(1, 9)),
    "MentHlth": list(range(0, 31)),
    "PhysHlth": list(range(0, 31)),
}
NUMERIC_FEATURES = ["BMI"]
BASE_FEATURES = BINARY_FEATURES + list(ALLOWED_CATEGORIES) + NUMERIC_FEATURES


def f1_threshold(y_true: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    if not thresholds.size:
        raise ValueError("Validation predictions do not contain thresholds")
    denom = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1], denom,
        out=np.zeros_like(denom), where=denom != 0,
    )
    index = int(np.argmax(f1_values))
    return float(thresholds[index]), float(f1_values[index])


def feature_fidelity(real_minority: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    categorical = set(BINARY_FEATURES) | set(ALLOWED_CATEGORIES)
    for feature in BASE_FEATURES:
        real = real_minority[feature]
        synth = synthetic[feature]
        if feature in categorical:
            categories = sorted(set(real.unique()) | set(synth.unique()))
            real_freq = real.value_counts(normalize=True).reindex(categories, fill_value=0)
            synth_freq = synth.value_counts(normalize=True).reindex(categories, fill_value=0)
            tvd = float(0.5 * np.abs(real_freq.to_numpy() - synth_freq.to_numpy()).sum())
            rows.append({"feature": feature, "kind": "categorical", "total_variation_distance": tvd,
                         "ks_statistic": np.nan, "wasserstein_distance": np.nan})
        else:
            rows.append({"feature": feature, "kind": "numeric", "total_variation_distance": np.nan,
                         "ks_statistic": float(ks_2samp(real, synth).statistic),
                         "wasserstein_distance": float(wasserstein_distance(real, synth))})
    return pd.DataFrame(rows)


def plot_marginals(real_minority: pd.DataFrame, synthetic: pd.DataFrame, path: Path) -> None:
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(7, 3, figsize=(18, 26))
    axes = axes.ravel()
    for axis, feature in zip(axes, BASE_FEATURES):
        real = real_minority[feature]
        synth = synthetic[feature]
        categories = sorted(set(real.unique()) | set(synth.unique()))
        real_freq = real.value_counts(normalize=True).reindex(categories, fill_value=0)
        synth_freq = synth.value_counts(normalize=True).reindex(categories, fill_value=0)
        locations = np.arange(len(categories))
        width = 0.42
        axis.bar(locations - width / 2, real_freq, width, label="Real train positives", color="#376996")
        axis.bar(locations + width / 2, synth_freq, width, label="Synthetic positives", color="#d9822b")
        axis.set_title(feature)
        axis.set_xticks(locations)
        if len(categories) > 12:
            axis.tick_params(axis="x", labelrotation=60)
    axes[-1].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.978), ncol=2)
    fig.suptitle("Training minority-class marginals: real vs decoded synthetic", y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.958))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_relationships(real_minority: pd.DataFrame, synthetic: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, float]:
    real_corr = real_minority[BASE_FEATURES].corr(method="spearman")
    synth_corr = synthetic[BASE_FEATURES].corr(method="spearman")
    difference = synth_corr - real_corr
    upper = np.triu(np.ones(difference.shape, dtype=bool), k=1)
    values = np.abs(difference.to_numpy()[upper])
    mean_abs_delta = float(np.nanmean(values))

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    sns.heatmap(real_corr, vmin=-1, vmax=1, center=0, cmap="vlag", ax=axes[0], cbar=False)
    axes[0].set_title("Real training positives")
    sns.heatmap(synth_corr, vmin=-1, vmax=1, center=0, cmap="vlag", ax=axes[1], cbar=False)
    axes[1].set_title("Synthetic positives")
    sns.heatmap(difference, vmin=-1, vmax=1, center=0, cmap="vlag", ax=axes[2])
    axes[2].set_title("Synthetic − real Spearman correlation")
    fig.suptitle(f"Feature relationships (mean |off-diagonal correlation delta| = {mean_abs_delta:.4f})")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    difference.to_csv(path.parent / "spearman_correlation_difference.csv")
    return difference, mean_abs_delta


def main() -> None:
    experiment_start = time.perf_counter()
    config = load_config(str(REPO_ROOT / "config.yaml"))
    seed = int(config["data"]["random_state"])
    logger = logging.getLogger("diffusion_augmentation")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(handler)
    preprocessor = DataPreprocessor(config, logger)
    (
        X_train, X_validation, X_test, y_train, y_validation, y_test,
        train_df, validation_df, test_df,
    ) = preprocessor.preprocess(config["data"]["raw_path"])

    baseline_manifest_path = REPO_ROOT / config["data"]["split_manifest_path"]
    previous_split = json.loads(baseline_manifest_path.read_text())
    current_split = preprocessor.split_manifest or {}
    for field in ("dataset_sha256", "split_seeds", "partitions", "cross_partition_duplicate_groups"):
        if current_split.get(field) != previous_split.get(field):
            raise RuntimeError(f"Current partition metadata differs from saved split manifest field: {field}")

    output_dir = REPO_ROOT / "results/diabetes_binary/tabddpm_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    synthetic_path = output_dir / "synthetic_minority_samples.csv"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/generate_ddpm_minority.py")],
        cwd=REPO_ROOT,
        check=True,
    )
    generation_manifest_path = output_dir / "generation_manifest.json"
    generation_metadata = json.loads(generation_manifest_path.read_text())
    synthetic_decoded = pd.read_csv(synthetic_path)
    synthetic_count = int(generation_metadata["synthetic_sample_count"])
    fidelity_path = output_dir / "feature_fidelity.csv"
    metrics_path = output_dir / "xgboost_comparison.csv"
    manifest_path = output_dir / "experiment_manifest.json"

    feature_names = preprocessor.get_feature_names()
    positive_mask = y_train == 1
    real_minority_scaled = X_train[positive_mask]
    train_unscaled = pd.DataFrame(
        preprocessor.scaler.inverse_transform(train_df[feature_names].to_numpy()),
        columns=feature_names,
    )
    real_minority_raw = train_unscaled.loc[positive_mask, BASE_FEATURES].reset_index(drop=True)
    # Remove floating-point round-trip noise from StandardScaler before exact
    # category-frequency and relationship comparisons.
    for feature in BINARY_FEATURES + list(ALLOWED_CATEGORIES) + NUMERIC_FEATURES:
        real_minority_raw[feature] = np.rint(real_minority_raw[feature]).astype(int)
    # Reuse the training-fitted scaler and the same feature ordering as real rows.
    target_column = config["data"]["target_column"]
    synthetic_engineered = preprocessor.apply_feature_engineering(
        synthetic_decoded.drop(columns=[target_column])
    )
    synthetic_scaled = preprocessor.scaler.transform(synthetic_engineered[feature_names].to_numpy())
    augmented_X_train = np.vstack([X_train, synthetic_scaled])
    augmented_y_train = np.concatenate([y_train, np.ones(synthetic_count, dtype=y_train.dtype)])

    original_positive = int(np.sum(y_train == 1))
    original_negative = int(np.sum(y_train == 0))
    augmented_positive = int(np.sum(augmented_y_train == 1))
    augmented_negative = int(np.sum(augmented_y_train == 0))
    fixed_scale_pos_weight = original_negative / original_positive
    xgb_config = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": seed,
        "n_jobs": 1,
        "scale_pos_weight": fixed_scale_pos_weight,
        "other_parameters": "XGBClassifier library defaults",
    }

    estimators = {
        "original_training_data": XGBClassifier(**{k: v for k, v in xgb_config.items() if k != "other_parameters"}),
        "ddpm_augmented_training_data": XGBClassifier(**{k: v for k, v in xgb_config.items() if k != "other_parameters"}),
    }
    train_arrays = {
        "original_training_data": (X_train, y_train),
        "ddpm_augmented_training_data": (augmented_X_train, augmented_y_train),
    }

    validation_choices: dict[str, dict[str, float]] = {}
    fitted_models = {}
    xgb_training_runtime: dict[str, float] = {}
    for name, estimator in estimators.items():
        logger.info("Fitting XGBoost on %s", name)
        xgb_start = time.perf_counter()
        estimator.fit(*train_arrays[name])
        xgb_training_runtime[name] = time.perf_counter() - xgb_start
        val_probability = estimator.predict_proba(X_validation)[:, 1]
        threshold, val_f1 = f1_threshold(y_validation, val_probability)
        fitted_models[name] = estimator
        validation_choices[name] = {"threshold": threshold, "validation_f1": val_f1}

    manifest: dict[str, Any] = {
        "status": "validation_complete_test_pending",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method_name_caveat": "The repository implementation is a generic continuous Gaussian DDPM, not canonical mixed-type TabDDPM. Findings apply to this implementation with explicit domain projection.",
        "dataset": config["data"]["raw_path"],
        "target": config["data"]["target_column"],
        "dataset_sha256": current_split.get("dataset_sha256"),
        "fixed_split_manifest": str(baseline_manifest_path.relative_to(REPO_ROOT)),
        "partition_rows": {"train": len(y_train), "validation": len(y_validation), "test": len(y_test)},
        "partition_positive_counts": {"train": original_positive, "validation": int(np.sum(y_validation == 1)), "test": int(np.sum(y_test == 1))},
        "random_seed": seed,
        "model_seeds": {"diffusion_torch_numpy_python": seed, "xgboost_original": seed, "xgboost_augmented": seed},
        "generation_settings": {
            "implementation_class": generation_metadata["implementation"],
            "training_rows": int(positive_mask.sum()),
            "training_source": "positive-class rows from training partition only; preprocessed with train-fitted scaler",
            "synthetic_class_label": 1,
            "synthetic_samples_requested_and_generated": synthetic_count,
            "generation_settings": generation_metadata["generation_settings"],
            "training_runtime_seconds": generation_metadata["training_runtime_seconds"],
            "generation_runtime_seconds": generation_metadata["generation_runtime_seconds"],
            "runtime_excludes": "XGBoost fitting, fidelity calculations, and plot rendering",
        },
        "domain_validation": {
            "pre_projection_violations_by_feature": generation_metadata["pre_projection_violations_by_feature"],
            "post_projection_invalid_values": generation_metadata["post_projection_invalid_values"],
            "binary_features": BINARY_FEATURES,
            "allowed_categories": ALLOWED_CATEGORIES,
            "numeric_ranges_from_training_only": generation_metadata["training_derived_numeric_ranges"],
            "projection": generation_metadata["domain_projection"],
        },
        "class_balance": {
            "original_train": {"class_0": original_negative, "class_1": original_positive},
            "augmented_train": {"class_0": augmented_negative, "class_1": augmented_positive},
            "minority_fraction_original": original_positive / len(y_train),
            "minority_fraction_augmented": augmented_positive / len(augmented_y_train),
            "positive_to_negative_ratio_augmented": augmented_positive / augmented_negative,
        },
        "xgboost_configuration_shared_by_both_models": xgb_config,
        "xgboost_training_runtime_seconds": xgb_training_runtime,
        "imbalance_strategy": "Fixed scale_pos_weight derived from original training labels and held constant for both models, isolating the effect of adding synthetic rows.",
        "validation_threshold_selection": {"method": "maximize positive-class F1", "fixed_choices": validation_choices},
        "fidelity_procedure": {
            "comparison_reference": "real positive-class training rows only",
            "categorical_marginals": "total variation distance",
            "numeric_marginals": "two-sample Kolmogorov-Smirnov statistic and Wasserstein distance",
            "feature_relationships": "pairwise Spearman correlation matrices; mean absolute off-diagonal correlation difference",
        },
        "software_versions": {
            "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "torch": generation_metadata["torch_version"], "xgboost": __import__("xgboost").__version__,
        },
        "validation_test_is_real_only": True,
        "test_metrics": "pending",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")

    # Both fitted models, parameters, and validation thresholds are now fixed.
    result_rows = []
    test_probas: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    test_evaluation_start = time.perf_counter()
    for name, model in fitted_models.items():
        probability = model.predict_proba(X_test)[:, 1]
        threshold = validation_choices[name]["threshold"]
        test_probas[name] = probability
        test_preds[name] = (probability >= threshold).astype(int)
        cal = compute_calibration_metrics(y_test, probability, n_bins=10, strategy="uniform")
        result_rows.append({
            "model": name,
            "status": "evaluated",
            "validation_threshold": threshold,
            "validation_f1_at_threshold": validation_choices[name]["validation_f1"],
            "n_train_original": len(y_train),
            "n_train_effective": len(train_arrays[name][1]),
            "n_synthetic_added": synthetic_count if name == "ddpm_augmented_training_data" else 0,
            **test_metrics(y_test, probability, threshold),
            "brier_score": cal["brier_score"],
            "log_loss": cal["log_loss"],
            "ece": cal["ece"],
        })
    comparison = pd.DataFrame(result_rows)
    test_evaluation_runtime_seconds = time.perf_counter() - test_evaluation_start
    comparison.to_csv(metrics_path, index=False)

    stat_tests = {
        "delong_roc_auc": delong_test(
            y_test, test_probas["ddpm_augmented_training_data"], test_probas["original_training_data"]
        ),
        "paired_bootstrap_pr_auc": paired_bootstrap_test(
            y_test,
            test_probas["ddpm_augmented_training_data"],
            test_probas["original_training_data"],
            metric="pr_auc",
            n_bootstrap=1000,
            random_state=seed,
        ),
        "paired_bootstrap_f1": paired_bootstrap_test(
            y_test,
            test_probas["ddpm_augmented_training_data"],
            test_probas["original_training_data"],
            metric="f1",
            threshold_a=validation_choices["ddpm_augmented_training_data"]["threshold"],
            threshold_b=validation_choices["original_training_data"]["threshold"],
            n_bootstrap=1000,
            random_state=seed,
        ),
        "mcnemar": mcnemar_test(
            y_test, test_preds["ddpm_augmented_training_data"], test_preds["original_training_data"]
        ),
    }

    feature_results = feature_fidelity(real_minority_raw, synthetic_decoded)
    feature_results.to_csv(fidelity_path, index=False)
    val_unscaled = pd.DataFrame(
        preprocessor.scaler.inverse_transform(validation_df[feature_names].to_numpy()),
        columns=feature_names,
    )
    real_val_minority = val_unscaled.loc[y_validation == 1, BASE_FEATURES].reset_index(drop=True)
    c2st_summary = classifier_two_sample_test(
        real_minority_raw[BASE_FEATURES], synthetic_decoded[BASE_FEATURES], random_state=seed
    )
    dcr_summary = distance_to_closest_record(
        real_minority_raw[BASE_FEATURES],
        synthetic_decoded[BASE_FEATURES],
        real_holdout=real_val_minority,
        random_state=seed,
    )
    tstr_summary = evaluate_tstr_utility(
        X_train, y_train, synthetic_scaled, X_test, y_test, random_state=seed
    )
    domain_consistency = check_brfss_domain_consistency(
        synthetic_decoded[BASE_FEATURES], BINARY_FEATURES, ALLOWED_CATEGORIES
    )
    _, mean_abs_corr_delta = plot_relationships(
        real_minority_raw, synthetic_decoded, output_dir / "spearman_relationships.png"
    )
    plot_marginals(real_minority_raw, synthetic_decoded, output_dir / "feature_marginals.png")

    metrics_figure, metrics_axis = plt.subplots(figsize=(10, 6))
    metric_names = ["roc_auc", "pr_auc_average_precision", "f1_score"]
    x = np.arange(len(metric_names))
    width = 0.36
    for index, row in comparison.iterrows():
        metrics_axis.bar(
            x + (index - 0.5) * width,
            [row[metric] for metric in metric_names],
            width,
            label=row["model"],
        )
    metrics_axis.set_xticks(x, ["ROC-AUC", "PR-AUC (AP)", "F1"])
    metrics_axis.set_ylim(0, 1)
    metrics_axis.set_ylabel("Test score")
    metrics_axis.set_title("Default XGBoost: original vs DDPM-augmented train")
    metrics_axis.legend()
    metrics_figure.tight_layout()
    metrics_figure.savefig(output_dir / "test_metrics_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(metrics_figure)

    manifest["status"] = "complete"
    manifest["test_metrics"] = "computed once after model configurations and validation thresholds were fixed"
    manifest["results_csv"] = str(metrics_path.relative_to(REPO_ROOT))
    manifest["synthetic_samples_csv"] = str(synthetic_path.relative_to(REPO_ROOT))
    manifest["feature_fidelity_csv"] = str(fidelity_path.relative_to(REPO_ROOT))
    manifest["fidelity_summary"] = {
        "mean_absolute_off_diagonal_spearman_correlation_difference": mean_abs_corr_delta,
        "mean_categorical_total_variation_distance": float(feature_results["total_variation_distance"].mean()),
        "mean_numeric_ks_statistic": float(feature_results["ks_statistic"].mean()),
        "mean_numeric_wasserstein_distance": float(feature_results["wasserstein_distance"].mean()),
        "c2st": c2st_summary,
        "privacy_dcr": dcr_summary,
        "tstr_utility": tstr_summary,
        "domain_consistency": domain_consistency,
    }
    manifest["statistical_tests_augmented_vs_original"] = stat_tests
    manifest["test_evaluation_runtime_seconds"] = test_evaluation_runtime_seconds
    manifest["total_experiment_runtime_seconds"] = time.perf_counter() - experiment_start
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")

    print(f"Experiment outputs: {output_dir}")
    print(comparison.to_string(index=False))
    print("Fidelity summary:", json.dumps(manifest["fidelity_summary"], indent=2))
    print("Pre-projection domain violations:", json.dumps(generation_metadata["pre_projection_violations_by_feature"], sort_keys=True))
    print("Training runtime seconds:", round(generation_metadata["training_runtime_seconds"], 3))
    print("Generation runtime seconds:", round(generation_metadata["generation_runtime_seconds"], 3))


if __name__ == "__main__":
    main()
