"""Stacking ensemble classifier combining XGBoost, Random Forest, and Gradient Boosting."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


class EnsembleModel:
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.random_state = int(config.get("data", {}).get("random_state", 42))
        self.base_models: Dict[str, Any] = {}
        self.meta_model: LogisticRegression | None = None
        self.scaler = None

    def create_base_models(self, y_train: np.ndarray | None = None) -> Dict[str, Any]:
        self.logger.info("Creating base models")
        scale_pos_weight = 1.0
        if y_train is not None:
            pos = int(np.sum(y_train == 1))
            neg = int(np.sum(y_train == 0))
            if pos > 0:
                scale_pos_weight = float(neg) / pos

        models = {
            "xgboost": xgb.XGBClassifier(
                objective="binary:logistic",
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                random_state=self.random_state,
                eval_metric="logloss",
                n_jobs=1,
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=1,
            ),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.08,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state,
            ),
        }
        self.base_models = models
        return models

    def train_base_models(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, np.ndarray]:
        self.logger.info("Training base models with out-of-fold predictions")
        predictions: Dict[str, np.ndarray] = {}
        min_class_count = int(np.min(np.bincount(np.asarray(y_train, dtype=int))))
        n_splits = max(2, min(5, min_class_count))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

        for name, model in self.base_models.items():
            self.logger.info("Cross-validating %s (%d folds)", name, n_splits)
            cv_preds = cross_val_predict(
                model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
            )[:, 1]
            predictions[name] = cv_preds
            cv_auc = roc_auc_score(y_train, cv_preds)
            self.logger.info("%s out-of-fold ROC-AUC: %.4f", name, cv_auc)
        return predictions

    def train_meta_model(self, predictions: Dict[str, np.ndarray], y_train: np.ndarray) -> None:
        self.logger.info("Training meta-model")
        meta_features = np.column_stack(list(predictions.values()))
        self.meta_model = LogisticRegression(C=1.0, class_weight="balanced", random_state=self.random_state, max_iter=1000)
        self.meta_model.fit(meta_features, y_train)
        self.logger.info("Meta-model trained")

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.logger.info("Training ensemble model")
        self.create_base_models(y_train=y_train)
        predictions = self.train_base_models(X_train, y_train)
        self.train_meta_model(predictions, y_train)
        for name, model in self.base_models.items():
            self.logger.info("Fitting %s on full training data", name)
            model.fit(X_train, y_train)
        self.logger.info("Ensemble model training completed")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.meta_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        base_preds = [model.predict_proba(X)[:, 1] for model in self.base_models.values()]
        meta_features = np.column_stack(base_preds)
        return self.meta_model.predict_proba(meta_features)[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
        y_proba = self.predict_proba(X_test)
        y_pred = (y_proba >= threshold).astype(int)
        return {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
        }

    def save(self, save_path: str | Path) -> None:
        save_file = Path(save_path)
        save_file.parent.mkdir(parents=True, exist_ok=True)
        model_data = {"base_models": self.base_models, "meta_model": self.meta_model}
        joblib.dump(model_data, save_file)
        self.logger.info("Ensemble model saved to %s", save_file)

    def load(self, load_path: str | Path) -> None:
        model_data = joblib.load(load_path)
        self.base_models = model_data["base_models"]
        self.meta_model = model_data["meta_model"]
        self.logger.info("Ensemble model loaded from %s", load_path)
