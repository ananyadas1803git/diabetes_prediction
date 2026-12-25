#!/usr/bin/env python3
"""Train the repository's continuous DDPM on train positives and decode samples."""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diffusion.tabular_diffusion import TabularDiffusion
from src.preprocessing.preprocessor import DataPreprocessor
from src.utils.config import load_config
from src.utils.seed import set_seed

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
BASE_FEATURES = BINARY_FEATURES + list(ALLOWED_CATEGORIES) + ["BMI"]


def main() -> None:
    config = load_config(str(REPO_ROOT / "config.yaml"))
    seed = int(config["data"]["random_state"])
    set_seed(seed)
    logger = logging.getLogger("ddpm_sample_generation")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(handler)

    preprocessor = DataPreprocessor(config, logger)
    X_train, _, _, y_train, _, _, train_df, _, _ = preprocessor.preprocess(config["data"]["raw_path"])
    saved_split_path = REPO_ROOT / config["data"]["split_manifest_path"]
    saved_split = json.loads(saved_split_path.read_text())
    current_split = preprocessor.split_manifest or {}
    for field in ("dataset_sha256", "split_seeds", "partitions", "cross_partition_duplicate_groups"):
        if current_split.get(field) != saved_split.get(field):
            raise RuntimeError(f"Regenerated split differs from fixed split manifest field {field}")

    feature_names = preprocessor.get_feature_names()
    positive_mask = y_train == 1
    train_unscaled = pd.DataFrame(
        preprocessor.scaler.inverse_transform(train_df[feature_names].to_numpy()),
        columns=feature_names,
    )
    numeric_ranges = {
        "BMI": (
            int(np.floor(train_unscaled["BMI"].min())),
            int(np.ceil(train_unscaled["BMI"].max())),
        )
    }
    generation_config = dict(config["diffusion"])
    sample_count = int(generation_config.get("num_synthetic_samples", 200))
    model_config = dict(config)
    model_config["diffusion"] = dict(generation_config)
    model_config["diffusion"]["generate_positive_synthetic_only"] = True
    model = TabularDiffusion(model_config, logger)

    start = time.perf_counter()
    model.train(X_train[positive_mask], feature_names)
    training_seconds = time.perf_counter() - start
    start = time.perf_counter()
    generated_scaled = model.generate(sample_count).to_numpy()
    generation_seconds = time.perf_counter() - start
    generated = pd.DataFrame(
        preprocessor.scaler.inverse_transform(generated_scaled), columns=feature_names
    )

    violations: dict[str, int] = {}
    for feature in BINARY_FEATURES:
        violations[feature] = int((~generated[feature].isin([0, 1])).sum())
    for feature, allowed in ALLOWED_CATEGORIES.items():
        values = generated[feature].to_numpy()
        valid = np.isclose(values, np.rint(values)) & np.isin(np.rint(values), allowed)
        violations[feature] = int((~valid).sum())
    for feature, (minimum, maximum) in numeric_ranges.items():
        values = generated[feature].to_numpy()
        valid = np.isclose(values, np.rint(values)) & (values >= minimum) & (values <= maximum)
        violations[feature] = int((~valid).sum())

    decoded = generated.copy()
    for feature in BINARY_FEATURES:
        decoded[feature] = (decoded[feature] >= 0.5).astype(int)
    for feature, allowed in ALLOWED_CATEGORIES.items():
        decoded[feature] = np.rint(decoded[feature]).clip(min(allowed), max(allowed)).astype(int)
    for feature, (minimum, maximum) in numeric_ranges.items():
        decoded[feature] = np.rint(decoded[feature]).clip(minimum, maximum).astype(int)
    decoded["lifestyle_risk"] = decoded[["Smoker", "HvyAlcoholConsump", "DiffWalk"]].sum(axis=1)
    decoded["healthy_habits"] = decoded[["PhysActivity", "Fruits", "Veggies"]].sum(axis=1)
    decoded["age_bmi_interaction"] = decoded["Age"] * decoded["BMI"]
    decoded[config["data"]["target_column"]] = 1

    post_projection_invalid_values = 0
    for feature in BINARY_FEATURES:
        post_projection_invalid_values += int((~decoded[feature].isin([0, 1])).sum())
    for feature, allowed in ALLOWED_CATEGORIES.items():
        post_projection_invalid_values += int((~decoded[feature].isin(allowed)).sum())
    for feature, (minimum, maximum) in numeric_ranges.items():
        post_projection_invalid_values += int(
            (~decoded[feature].between(minimum, maximum) | ~np.isclose(decoded[feature], np.rint(decoded[feature]))).sum()
        )
    if post_projection_invalid_values:
        raise ValueError(f"Decoded synthetic rows violate {post_projection_invalid_values} feature-domain constraints")

    output_dir = REPO_ROOT / "results/diabetes_binary/tabddpm_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    synthetic_path = output_dir / "synthetic_minority_samples.csv"
    decoded[BASE_FEATURES + [config["data"]["target_column"]]].to_csv(synthetic_path, index=False)
    metadata = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "implementation": "src.diffusion.tabular_diffusion.TabularDiffusion; continuous Gaussian DDPM, not canonical mixed-type TabDDPM",
        "random_seed": seed,
        "training_partition_rows": int(len(y_train)),
        "minority_training_rows": int(positive_mask.sum()),
        "training_labels_used": [1],
        "synthetic_class_label": 1,
        "synthetic_sample_count": int(len(decoded)),
        "generation_settings": generation_config,
        "training_runtime_seconds": training_seconds,
        "generation_runtime_seconds": generation_seconds,
        "pre_projection_violations_by_feature": violations,
        "post_projection_invalid_values": post_projection_invalid_values,
        "training_derived_numeric_ranges": numeric_ranges,
        "domain_projection": "inverse train-fitted scaling; threshold binary features; round and clip ordinal/count/BMI values; recompute derived features",
        "split_dataset_sha256": current_split["dataset_sha256"],
        "synthetic_samples_csv": str(synthetic_path.relative_to(REPO_ROOT)),
        "torch_version": torch.__version__,
    }
    (output_dir / "generation_manifest.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
