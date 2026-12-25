"""Synthetic tabular data fidelity, separability (C2ST), privacy (DCR), and utility checks."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def classifier_two_sample_test(
    real_data: np.ndarray | pd.DataFrame,
    synthetic_data: np.ndarray | pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    max_real_samples: int = 5000,
) -> Dict[str, float]:
    """Classifier Two-Sample Test (C2ST) distinguishing real vs synthetic rows.

    Returns mean CV ROC-AUC:
    - ~0.50: indistinguishable distributions (ideal fidelity)
    - ~1.00: trivially separable (poor fidelity / domain artifacts)
    """
    real_arr = np.asarray(real_data, dtype=np.float64)
    synth_arr = np.asarray(synthetic_data, dtype=np.float64)
    if len(synth_arr) < 4 or len(real_arr) < 4:
        raise ValueError("C2ST requires at least 4 real and 4 synthetic samples")

    rng = np.random.default_rng(random_state)
    # Match real sample size closely (capped) so class balance reflects separability cleanly.
    target_real = min(len(real_arr), max(len(synth_arr), min(max_real_samples, len(synth_arr) * 5)))
    if len(real_arr) > target_real:
        real_idx = rng.choice(len(real_arr), size=target_real, replace=False)
        real_sub = real_arr[real_idx]
    else:
        real_sub = real_arr

    X = np.vstack([real_sub, synth_arr])
    y = np.concatenate([np.zeros(len(real_sub), dtype=int), np.ones(len(synth_arr), dtype=int)])
    effective_splits = max(2, min(n_splits, int(np.min(np.bincount(y)))))
    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=random_state),
    )
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    return {
        "c2st_roc_auc_mean": float(np.mean(scores)),
        "c2st_roc_auc_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "n_real": int(len(real_sub)),
        "n_synthetic": int(len(synth_arr)),
        "cv_folds": int(effective_splits),
    }


def distance_to_closest_record(
    real_train: np.ndarray | pd.DataFrame,
    synthetic_data: np.ndarray | pd.DataFrame,
    real_holdout: np.ndarray | pd.DataFrame | None = None,
    max_reference_samples: int = 20000,
    random_state: int = 42,
) -> Dict[str, float]:
    """Privacy & memorization check via standardized Euclidean Distance to Closest Record (DCR).

    Compares nearest-neighbor distances of synthetic samples against real training
    records (exact matches signal memorization/copying) and optionally against a
    real held-out baseline to interpret whether DCR is abnormally small.
    """
    train_arr = np.asarray(real_train, dtype=np.float64)
    synth_arr = np.asarray(synthetic_data, dtype=np.float64)
    rng = np.random.default_rng(random_state)
    if len(train_arr) > max_reference_samples:
        train_ref = train_arr[rng.choice(len(train_arr), size=max_reference_samples, replace=False)]
    else:
        train_ref = train_arr

    scaler = StandardScaler().fit(train_ref)
    train_scaled = scaler.transform(train_ref)
    synth_scaled = scaler.transform(synth_arr)

    nn = NearestNeighbors(n_neighbors=1, metric="euclidean", n_jobs=1).fit(train_scaled)
    synth_dists, _ = nn.kneighbors(synth_scaled)
    synth_d = synth_dists.ravel()

    result: Dict[str, float] = {
        "synth_to_train_dcr_median": float(np.median(synth_d)),
        "synth_to_train_dcr_p05": float(np.percentile(synth_d, 5)),
        "synth_to_train_dcr_mean": float(np.mean(synth_d)),
        "synth_exact_match_rate": float(np.mean(synth_d <= 1e-8)),
        "n_reference_train": int(len(train_ref)),
        "n_synthetic": int(len(synth_arr)),
    }
    if real_holdout is not None and len(real_holdout) > 0:
        hold_arr = np.asarray(real_holdout, dtype=np.float64)
        if len(hold_arr) > len(synth_arr) and len(hold_arr) > 2000:
            hold_arr = hold_arr[rng.choice(len(hold_arr), size=max(len(synth_arr), 2000), replace=False)]
        hold_d = nn.kneighbors(scaler.transform(hold_arr))[0].ravel()
        result["holdout_to_train_dcr_median"] = float(np.median(hold_d))
        result["holdout_to_train_dcr_p05"] = float(np.percentile(hold_d, 5))
        result["dcr_median_ratio_synth_over_holdout"] = (
            float(np.median(synth_d) / np.median(hold_d)) if np.median(hold_d) > 0 else float("nan")
        )
    return result


def evaluate_tstr_utility(
    X_train_real: np.ndarray,
    y_train_real: np.ndarray,
    X_synth_pos: np.ndarray,
    X_test_real: np.ndarray,
    y_test_real: np.ndarray,
    random_state: int = 42,
) -> Dict[str, float]:
    """Compare downstream real-test ROC-AUC when training positives are replaced by synthetic positives."""
    X_neg = X_train_real[y_train_real == 0]
    X_tstr = np.vstack([X_neg, X_synth_pos])
    y_tstr = np.concatenate([np.zeros(len(X_neg), dtype=int), np.ones(len(X_synth_pos), dtype=int)])

    pos_tr = int(np.sum(y_train_real == 1))
    pos_sy = int(len(X_synth_pos))
    clf_real = make_pipeline(
        StandardScaler(),
        LogisticRegression(solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=random_state),
    ).fit(X_train_real, y_train_real)
    clf_tstr = make_pipeline(
        StandardScaler(),
        LogisticRegression(solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=random_state),
    ).fit(X_tstr, y_tstr)

    auc_real = float(roc_auc_score(y_test_real, clf_real.predict_proba(X_test_real)[:, 1]))
    auc_tstr = float(roc_auc_score(y_test_real, clf_tstr.predict_proba(X_test_real)[:, 1]))
    return {
        "trtr_logreg_roc_auc": auc_real,
        "tstr_pos_replaced_logreg_roc_auc": auc_tstr,
        "roc_auc_gap_tstr_minus_trtr": auc_tstr - auc_real,
        "n_real_positives": pos_tr,
        "n_synthetic_positives": pos_sy,
    }


def check_brfss_domain_consistency(df: pd.DataFrame, binary_features: Sequence[str], allowed_categories: Mapping[str, Sequence[int]]) -> Dict[str, Any]:
    """Check domain validity and expected clinical correlation signs on BRFSS rows."""
    invalid_counts: Dict[str, int] = {}
    for col in binary_features:
        if col in df.columns:
            invalid_counts[col] = int((~df[col].isin([0, 1])).sum())
    for col, allowed in allowed_categories.items():
        if col in df.columns:
            invalid_counts[col] = int((~df[col].isin(allowed)).sum())

    sign_checks: Dict[str, Any] = {}
    expected_positive_pairs = [("GenHlth", "PhysHlth"), ("GenHlth", "DiffWalk"), ("HighBP", "Age")]
    for a, b in expected_positive_pairs:
        if a in df.columns and b in df.columns and df[a].nunique() > 1 and df[b].nunique() > 1:
            corr = float(df[a].corr(df[b], method="spearman"))
            sign_checks[f"spearman_{a}_{b}"] = {"correlation": corr, "positive_as_expected": bool(corr > 0)}

    return {
        "total_invalid_values": int(sum(invalid_counts.values())),
        "invalid_by_feature": invalid_counts,
        "clinical_sign_checks": sign_checks,
    }
