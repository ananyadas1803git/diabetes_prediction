"""Integration smoke test for the stacking ensemble using a compact synthetic BRFSS-style CSV."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.feature_selection.feature_selector import FeatureSelector
from src.models.ensemble import EnsembleModel
from src.preprocessing.preprocessor import DataPreprocessor
from src.utils.config import load_config
from src.utils.logger import setup_logger


def test_ensemble_training_evaluation_and_save(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 180
    df = pd.DataFrame({
        "HighBP": rng.integers(0, 2, n),
        "HighChol": rng.integers(0, 2, n),
        "CholCheck": rng.integers(0, 2, n),
        "BMI": rng.normal(28.0, 5.0, n).clip(15, 50),
        "Smoker": rng.integers(0, 2, n),
        "Stroke": rng.integers(0, 2, n),
        "HeartDiseaseorAttack": rng.integers(0, 2, n),
        "PhysActivity": rng.integers(0, 2, n),
        "Fruits": rng.integers(0, 2, n),
        "Veggies": rng.integers(0, 2, n),
        "HvyAlcoholConsump": rng.integers(0, 2, n),
        "AnyHealthcare": rng.integers(0, 2, n),
        "NoDocbcCost": rng.integers(0, 2, n),
        "GenHlth": rng.integers(1, 6, n),
        "MentHlth": rng.integers(0, 31, n),
        "PhysHlth": rng.integers(0, 31, n),
        "DiffWalk": rng.integers(0, 2, n),
        "Sex": rng.integers(0, 2, n),
        "Age": rng.integers(1, 14, n),
        "Education": rng.integers(1, 7, n),
        "Income": rng.integers(1, 9, n),
        "Diabetes_binary": rng.binomial(1, 0.25, n),
    })
    raw_csv = tmp_path / "synthetic_brfss.csv"
    df.to_csv(raw_csv, index=False)

    config = load_config("config.yaml")
    config["data"]["raw_path"] = str(raw_csv)
    config["data"]["processed_path"] = str(tmp_path / "processed.csv")
    config["data"]["split_manifest_path"] = str(tmp_path / "split_manifest.json")
    config["feature_selection"]["n_features_to_select"] = 10

    logger = setup_logger("ensemble_test", level="ERROR")
    preprocessor = DataPreprocessor(config, logger)
    (
        X_train,
        _X_val,
        X_test,
        y_train,
        _y_val,
        y_test,
        _train_df,
        _val_df,
        _test_df,
    ) = preprocessor.preprocess(config["data"]["raw_path"], config["data"]["processed_path"])

    selector = FeatureSelector(config, logger)
    selected, X_train_selected = selector.select_features(X_train, y_train, preprocessor.get_feature_names())
    indices = [preprocessor.get_feature_names().index(feature) for feature in selected]

    ensemble = EnsembleModel(config, logger)
    ensemble.fit(X_train_selected, y_train)
    metrics = ensemble.evaluate(X_test[:, indices], y_test)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert 0.0 <= metrics["roc_auc"] <= 1.0

    output = tmp_path / "ensemble_model.joblib"
    ensemble.save(output)
    assert output.is_file()
    loaded = EnsembleModel(config, logger)
    loaded.load(output)
    assert np.allclose(loaded.predict_proba(X_test[:, indices]), ensemble.predict_proba(X_test[:, indices]))
