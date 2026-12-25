"""SHAP explainability utilities with stratified sampling and safe HTML/plot export."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


class SHAPExplainer:
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.save_path = Path(config["explainability"].get("save_path", "results"))
        self.save_path.mkdir(parents=True, exist_ok=True)
        self.explainer = None
        self.shap_values: Optional[np.ndarray] = None
        self.feature_names: Optional[list[str]] = None
        self._sampled_data: Optional[np.ndarray] = None
        self._sampled_labels: Optional[np.ndarray] = None

    def _base_value(self) -> float:
        ev = self.explainer.expected_value
        if isinstance(ev, (list, tuple, np.ndarray)):
            arr = np.asarray(ev).ravel()
            return float(arr[-1])
        return float(ev)

    @staticmethod
    def _normalize_shap_values(values: Any) -> np.ndarray:
        if isinstance(values, list):
            values = values[-1]
        arr = np.asarray(values)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
        return arr

    def _sample_rows(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray],
        num_samples: int,
        random_state: int,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        n = len(X)
        if n <= num_samples:
            return X, y
        rng = np.random.default_rng(random_state)
        if y is not None and len(np.unique(y)) >= 2:
            # Stratified random sample to preserve class prevalence.
            selected_indices = []
            classes, counts = np.unique(y, return_counts=True)
            for cls, cnt in zip(classes, counts):
                cls_idx = np.where(y == cls)[0]
                take = max(1, int(round(num_samples * (cnt / n))))
                take = min(take, len(cls_idx))
                selected_indices.append(rng.choice(cls_idx, size=take, replace=False))
            indices = np.concatenate(selected_indices)
            rng.shuffle(indices)
            indices = indices[:num_samples]
            return X[indices], y[indices]
        indices = rng.choice(n, size=num_samples, replace=False)
        return X[indices], (y[indices] if y is not None else None)

    def fit(
        self,
        model: Any,
        X_explain: np.ndarray,
        feature_names: Optional[list[str]] = None,
        y_explain: Optional[np.ndarray] = None,
    ) -> None:
        self.logger.info("Fitting SHAP explainer")
        self.feature_names = feature_names
        if hasattr(model, "estimator"):
            base_model = model.estimator
            self.logger.info("Using base model from CalibratedClassifierCV for SHAP explainer")
        elif hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
            base_model = model.calibrated_classifiers_[0].estimator
            self.logger.info("Using first fold base model from fitted CalibratedClassifierCV for SHAP explainer")
        else:
            base_model = model

        self.explainer = shap.TreeExplainer(base_model)
        num_samples = int(self.config["explainability"]["num_samples"])
        random_state = int(self.config.get("data", {}).get("random_state", 42))
        X_sample, y_sample = self._sample_rows(np.asarray(X_explain), y_explain, num_samples, random_state)
        self._sampled_data = X_sample
        self._sampled_labels = y_sample
        self.shap_values = self._normalize_shap_values(self.explainer.shap_values(X_sample))
        self.logger.info("SHAP explainer fitted on %d samples", len(X_sample))

    def plot_summary(self, save_name: str = "shap_summary.png") -> None:
        if self.shap_values is None:
            raise ValueError("Explainer not fitted. Call fit() first.")
        plt.figure(figsize=(10, 8))
        shap.summary_plot(self.shap_values, features=self._sampled_data, feature_names=self.feature_names, show=False)
        plt.tight_layout()
        save_file = self.save_path / save_name
        plt.savefig(save_file, dpi=150, bbox_inches="tight")
        plt.close()
        self.logger.info("Saved SHAP summary plot to %s", save_file)

    def plot_feature_importance(self, save_name: str = "shap_feature_importance.png") -> None:
        if self.shap_values is None:
            raise ValueError("Explainer not fitted. Call fit() first.")
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            self.shap_values,
            features=self._sampled_data,
            feature_names=self.feature_names,
            plot_type="bar",
            show=False,
        )
        plt.tight_layout()
        save_file = self.save_path / save_name
        plt.savefig(save_file, dpi=150, bbox_inches="tight")
        plt.close()
        self.logger.info("Saved SHAP feature importance plot to %s", save_file)

    def plot_waterfall(self, instance_idx: int = 0, save_name: Optional[str] = None) -> None:
        if self.shap_values is None or self._sampled_data is None:
            raise ValueError("Explainer not fitted. Call fit() first.")
        if instance_idx >= len(self.shap_values):
            raise ValueError(f"Instance index {instance_idx} out of range")
        plt.figure(figsize=(10, 8))
        shap.waterfall_plot(
            shap.Explanation(
                values=self.shap_values[instance_idx],
                base_values=self._base_value(),
                data=self._sampled_data[instance_idx],
                feature_names=self.feature_names,
            ),
            show=False,
        )
        plt.tight_layout()
        if save_name is None:
            save_name = f"shap_waterfall_{instance_idx}.png"
        save_file = self.save_path / save_name
        plt.savefig(save_file, dpi=150, bbox_inches="tight")
        plt.close()
        self.logger.info("Saved SHAP waterfall plot to %s", save_file)

    def plot_force(self, instance_idx: int = 0, save_name: Optional[str] = None) -> None:
        if self.shap_values is None or self._sampled_data is None:
            raise ValueError("Explainer not fitted. Call fit() first.")
        if instance_idx >= len(self.shap_values):
            raise ValueError(f"Instance index {instance_idx} out of range")
        if save_name is None:
            save_name = f"shap_force_{instance_idx}.html"
        save_file = self.save_path / save_name
        force_plot = shap.force_plot(
            self._base_value(),
            self.shap_values[instance_idx],
            features=self._sampled_data[instance_idx],
            feature_names=self.feature_names,
            show=False,
            matplotlib=False,
        )
        shap.save_html(str(save_file), force_plot)
        self.logger.info("Saved SHAP force plot to %s", save_file)

    def get_feature_importance_ranking(self) -> pd.DataFrame:
        if self.shap_values is None:
            raise ValueError("Explainer not fitted. Call fit() first.")
        mean_shap = np.abs(self.shap_values).mean(axis=0)
        importance_df = pd.DataFrame(
            {
                "feature": self.feature_names if self.feature_names else [f"f{i}" for i in range(len(mean_shap))],
                "mean_shap_value": mean_shap,
            }
        ).sort_values("mean_shap_value", ascending=False)
        importance_df["rank"] = range(1, len(importance_df) + 1)
        return importance_df

    def explain_instance(self, X_instance: np.ndarray, instance_idx: int = 0) -> Dict[str, Any]:
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit() first.")
        shap_values = self._normalize_shap_values(self.explainer.shap_values(np.asarray(X_instance).reshape(1, -1)))
        base_value = self._base_value()
        return {
            "base_value": base_value,
            "shap_values": shap_values[0].tolist(),
            "feature_names": self.feature_names,
            "prediction": float(base_value + shap_values[0].sum()),
        }

    def generate_all_plots(self) -> None:
        self.logger.info("Generating all SHAP plots")
        self.plot_summary()
        self.plot_feature_importance()
        for i in range(min(3, len(self.shap_values))):
            self.plot_waterfall(instance_idx=i)
        self.logger.info("All SHAP plots generated")
