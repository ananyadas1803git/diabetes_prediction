"""Ablation Study Script for Diabetes Prediction Framework.

Runs isolated experimental configurations using deep-copied configs and
per-configuration output directories, capturing real test metrics returned
by `main.py` rather than placeholder values.
"""

from __future__ import annotations

import argparse
import copy
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from main import main as run_pipeline


CONFIG_SPECS: dict[str, dict[str, Any]] = {
    "xgboost_only": {
        "label": "XGBoost Only",
        "augmentation_method": "none",
        "use_diffusion": False,
        "optimizer_type": "default",
    },
    "diffusion_xgboost": {
        "label": "Diffusion + XGBoost",
        "augmentation_method": "diffusion",
        "use_diffusion": True,
        "optimizer_type": "default",
    },
    "smote_xgboost": {
        "label": "SMOTE + XGBoost",
        "augmentation_method": "smote",
        "use_diffusion": False,
        "optimizer_type": "default",
    },
    "adasyn_xgboost": {
        "label": "ADASYN + XGBoost",
        "augmentation_method": "adasyn",
        "use_diffusion": False,
        "optimizer_type": "default",
    },
    "tso_hba_xgboost": {
        "label": "Diffusion + TSO-HBA + XGBoost",
        "augmentation_method": "diffusion",
        "use_diffusion": True,
        "optimizer_type": "tso_hba",
    },
    "optuna_xgboost": {
        "label": "Diffusion + Optuna + XGBoost",
        "augmentation_method": "diffusion",
        "use_diffusion": True,
        "optimizer_type": "optuna",
    },
}


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def save_config(config: dict[str, Any], config_path: str) -> None:
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)


def run_configuration(base_config: dict[str, Any], config_key: str, run_dir: Path) -> dict[str, Any]:
    spec = CONFIG_SPECS[config_key]
    label = spec["label"]
    print("\n" + "=" * 80)
    print(f"ABLATION STUDY - {label} ({config_key})")
    print("=" * 80)

    cfg = copy.deepcopy(base_config)
    cfg["diffusion"]["use_synthetic_augmentation"] = spec["use_diffusion"]
    cfg["data"]["augmentation_method"] = spec["augmentation_method"]
    cfg["data"]["rebalance_strategy"] = "none"
    cfg["optimization"]["optimizer_type"] = spec["optimizer_type"]

    out_dir = run_dir / config_key
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["evaluation"]["plots_path"] = str(out_dir)
    cfg["explainability"]["save_path"] = str(out_dir / "shap")
    cfg["data"]["run_manifest_path"] = str(out_dir / "run_manifest.json")
    cfg["model"]["save_path"] = str(out_dir / "model.joblib")
    cfg["model"]["scaler_path"] = str(out_dir / "scaler.joblib")
    cfg["model"]["feature_selector_path"] = str(out_dir / "feature_selector.joblib")

    temp_config = out_dir / f"config_{config_key}.yaml"
    save_config(cfg, str(temp_config))

    try:
        output = run_pipeline(
            config_path=str(temp_config),
            run_baselines=False,
            optimizer_override=spec["optimizer_type"],
        )
        metrics = output.get("metrics", {}) if isinstance(output, dict) else {}
        return {
            "Configuration": label,
            "ConfigKey": config_key,
            "Accuracy": metrics.get("accuracy"),
            "Precision": metrics.get("precision"),
            "Recall": metrics.get("recall"),
            "F1": metrics.get("f1"),
            "ROC-AUC": metrics.get("roc_auc"),
            "PR-AUC": metrics.get("pr_auc"),
            "MCC": metrics.get("mcc"),
            "Balanced Accuracy": metrics.get("balanced_accuracy"),
            "Specificity": metrics.get("specificity"),
            "Threshold": output.get("threshold") if isinstance(output, dict) else None,
            "Status": "success" if metrics else "failed",
            "Error": "" if metrics else "Pipeline returned no metrics",
        }
    except Exception as exc:
        print(f"Error in {label}: {exc}")
        return {
            "Configuration": label,
            "ConfigKey": config_key,
            "Accuracy": None,
            "Precision": None,
            "Recall": None,
            "F1": None,
            "ROC-AUC": None,
            "PR-AUC": None,
            "MCC": None,
            "Balanced Accuracy": None,
            "Specificity": None,
            "Threshold": None,
            "Status": "failed",
            "Error": str(exc),
        }


def collect_results(study_results: list[dict[str, Any]]) -> pd.DataFrame:
    columns = [
        "Configuration",
        "ConfigKey",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "PR-AUC",
        "MCC",
        "Balanced Accuracy",
        "Specificity",
        "Threshold",
        "Status",
        "Error",
    ]
    return pd.DataFrame(study_results, columns=columns)


def save_ablation_results(results: pd.DataFrame, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"\nAblation study results saved to {output_path}")


def main(config_path: str = "config.yaml", configurations: list[str] | None = None) -> pd.DataFrame:
    base_config = load_config(config_path)
    if configurations is None:
        configurations = list(CONFIG_SPECS.keys())

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_results_dir = Path(base_config["evaluation"].get("plots_path", "results"))
    run_dir = base_results_dir / "ablation" / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    study_results = []
    for config_key in configurations:
        if config_key not in CONFIG_SPECS:
            print(f"Unknown configuration: {config_key}")
            continue
        study_results.append(run_configuration(base_config, config_key, run_dir))

    results_df = collect_results(study_results)
    output_path = str(base_results_dir / f"ablation_study_{timestamp}.csv")
    save_ablation_results(results_df, output_path)

    print("\n" + "=" * 80)
    print("ABLATION STUDY SUMMARY")
    print("=" * 80)
    print(results_df.to_string(index=False))
    print("=" * 80)
    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation Study for Diabetes Prediction")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to configuration file")
    parser.add_argument(
        "--configs",
        type=str,
        nargs="+",
        choices=list(CONFIG_SPECS.keys()),
        default=list(CONFIG_SPECS.keys()),
        help="Configurations to run",
    )
    args = parser.parse_args()
    main(config_path=args.config, configurations=args.configs)
