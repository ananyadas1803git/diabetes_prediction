"""Baseline estimators used for fair, validation-thresholded pipeline comparisons."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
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
from sklearn.svm import SVC
from xgboost import XGBClassifier


class BaselineComparison:
    def __init__(self, config: dict[str, Any], logger: Any):
        self.config = config
        self.logger = logger
        self.results: dict[str, dict[str, Any]] = {}

    def _models(self, y_train: np.ndarray) -> dict[str, Any]:
        seed = self.config["data"]["random_state"]
        pos = int(np.sum(y_train == 1))
        neg = int(np.sum(y_train == 0))
        scale_pos_weight = float(neg) / pos if pos > 0 else 1.0
        return {
            "logistic_regression": LogisticRegression(
                solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=seed
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1
            ),
            "svm": SVC(probability=True, class_weight="balanced", random_state=seed),
            "default_xgboost": XGBClassifier(
                objective="binary:logistic",
                random_state=seed,
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                n_jobs=-1,
            ),
        }

    @staticmethod
    def _select_threshold(y_val: np.ndarray, val_proba: np.ndarray, method: str = "f1") -> float:
        if method == "fixed":
            return 0.5
        precision, recall, thresholds = precision_recall_curve(y_val, val_proba)
        if not len(thresholds):
            return 0.5
        denom = precision[:-1] + recall[:-1]
        scores = np.divide(2 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom != 0)
        return float(thresholds[int(np.argmax(scores))])

    def run_comparison(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        threshold_method: str = "f1",
    ) -> dict[str, dict[str, float]]:
        candidates = self._models(y_train)
        max_svm_rows = int(self.config.get("baseline", {}).get("max_svm_rows", 20000))
        for name in self.config["baseline"]["models"]:
            if name not in candidates:
                self.logger.warning("Unsupported baseline model: %s", name)
                continue
            if name == "svm" and len(X_train) > max_svm_rows:
                self.logger.warning(
                    "Skipping RBF SVC on %d rows (exceeds max_svm_rows=%d).", len(X_train), max_svm_rows
                )
                continue
            model = candidates[name].fit(X_train, y_train)
            if X_val is not None and y_val is not None:
                val_proba = model.predict_proba(X_val)[:, 1]
                threshold = self._select_threshold(y_val, val_proba, method=threshold_method)
            else:
                threshold = 0.5
            probabilities = model.predict_proba(X_test)
            pos_proba = probabilities[:, 1]
            predictions = (pos_proba >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
            metrics = {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "precision": float(precision_score(y_test, predictions, zero_division=0)),
                "recall": float(recall_score(y_test, predictions, zero_division=0)),
                "f1": float(f1_score(y_test, predictions, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, pos_proba)),
                "pr_auc": float(average_precision_score(y_test, pos_proba)),
                "mcc": float(matthews_corrcoef(y_test, predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
                "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
            }
            self.results[name] = {
                "model": model,
                "metrics": metrics,
                "threshold": threshold,
                "predictions": predictions,
                "probabilities": probabilities,
            }
        return {name: result["metrics"] for name, result in self.results.items()}
