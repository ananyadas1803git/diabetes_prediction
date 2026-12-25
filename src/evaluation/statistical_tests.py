"""Statistical validation utilities for binary classification benchmarks.

Provides:
- Fast non-parametric DeLong's test for paired ROC-AUC comparison
  (Sun & Xu, 2014 midrank algorithm).
- Stratified bootstrap confidence intervals for threshold-dependent and
  threshold-independent metrics.
- Paired bootstrap significance test (two-sided, with finite-sample correction).
- McNemar's test (exact binomial for small discordant counts, continuity-corrected
  chi-squared otherwise).
- Wilcoxon signed-rank test across repeated CV folds or random seeds.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    result = np.empty(n, dtype=np.float64)
    result[order] = midranks
    return result


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute AUCs and DeLong covariance matrix for k classifiers.

    `predictions_sorted_transposed` has shape (k, n_pos + n_neg) with all
    positive examples placed first.
    """
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    k = predictions_sorted_transposed.shape[0]
    positive = predictions_sorted_transposed[:, :m]
    negative = predictions_sorted_transposed[:, m:]

    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = _compute_midrank(positive[r])
        ty[r] = _compute_midrank(negative[r])
        tz[r] = _compute_midrank(predictions_sorted_transposed[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01, ddof=1) if m > 1 else np.zeros((k, k), dtype=np.float64)
    sy = np.cov(v10, ddof=1) if n > 1 else np.zeros((k, k), dtype=np.float64)
    sx = np.atleast_2d(sx)
    sy = np.atleast_2d(sy)
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_test(
    y_true: Sequence[int] | np.ndarray,
    proba_a: Sequence[float] | np.ndarray,
    proba_b: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Two-sided paired DeLong's test comparing ROC-AUC(a) vs ROC-AUC(b)."""
    y = np.asarray(y_true, dtype=int).ravel()
    pa = np.asarray(proba_a, dtype=np.float64).ravel()
    pb = np.asarray(proba_b, dtype=np.float64).ravel()
    if not (len(y) == len(pa) == len(pb)):
        raise ValueError("y_true, proba_a, and proba_b must have equal length")

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        raise ValueError("DeLong's test requires at least 2 positive and 2 negative samples")

    order = np.concatenate([pos_idx, neg_idx])
    preds = np.vstack([pa[order], pb[order]])
    aucs, cov = _fast_delong(preds, len(pos_idx))
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])

    if var_diff <= 1e-18:
        z_stat = 0.0
        p_value = 1.0
        se = 0.0
    else:
        se = float(np.sqrt(var_diff))
        z_stat = diff / se
        p_value = float(2.0 * stats.norm.sf(abs(z_stat)))

    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff": diff,
        "se_diff": se,
        "z_stat": float(z_stat),
        "p_value": p_value,
        "ci_low": float(diff - z_crit * se),
        "ci_high": float(diff + z_crit * se),
    }


def _default_metric_fn(metric: str, threshold: float) -> Callable[[np.ndarray, np.ndarray], float]:
    if metric == "roc_auc":
        return lambda y, p: float(roc_auc_score(y, p))
    if metric in ("pr_auc", "average_precision"):
        return lambda y, p: float(average_precision_score(y, p))
    if metric == "brier_score":
        return lambda y, p: float(brier_score_loss(y, p))
    if metric == "log_loss":
        return lambda y, p: float(log_loss(y, np.clip(p, 1e-15, 1.0 - 1e-15), labels=[0, 1]))
    if metric == "f1":
        return lambda y, p: float(f1_score(y, (p >= threshold).astype(int), zero_division=0))
    if metric == "mcc":
        return lambda y, p: float(matthews_corrcoef(y, (p >= threshold).astype(int)))
    if metric == "balanced_accuracy":
        return lambda y, p: float(balanced_accuracy_score(y, (p >= threshold).astype(int)))
    if metric == "precision":
        return lambda y, p: float(precision_score(y, (p >= threshold).astype(int), zero_division=0))
    if metric == "recall":
        return lambda y, p: float(recall_score(y, (p >= threshold).astype(int), zero_division=0))
    if metric == "specificity":
        def _spec(y: np.ndarray, p: np.ndarray) -> float:
            pred = (p >= threshold).astype(int)
            neg = y == 0
            return float(np.sum((pred == 0) & neg) / np.sum(neg)) if np.any(neg) else float("nan")
        return _spec
    raise ValueError(f"Unsupported bootstrap metric: {metric!r}")


def bootstrap_metric_ci(
    y_true: Sequence[int] | np.ndarray,
    y_proba: Sequence[float] | np.ndarray,
    metric: str = "roc_auc",
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = 42,
    metric_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> Dict[str, float]:
    """Stratified percentile bootstrap confidence interval for a single model."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(y_proba, dtype=np.float64).ravel()
    fn = metric_fn if metric_fn is not None else _default_metric_fn(metric, threshold)
    point = float(fn(y, p))

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(random_state)
    alpha = 1.0 - confidence

    samples = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        idx_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([idx_pos, idx_neg])
        samples[i] = fn(y[idx], p[idx])

    return {
        "estimate": point,
        "std": float(np.nanstd(samples, ddof=1)),
        "ci_low": float(np.nanpercentile(samples, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.nanpercentile(samples, 100.0 * (1.0 - alpha / 2.0))),
        "confidence": float(confidence),
        "n_bootstrap": int(n_bootstrap),
    }


def paired_bootstrap_test(
    y_true: Sequence[int] | np.ndarray,
    proba_a: Sequence[float] | np.ndarray,
    proba_b: Sequence[float] | np.ndarray,
    metric: str = "pr_auc",
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> Dict[str, float]:
    """Paired stratified bootstrap test for metric(a) - metric(b) != 0."""
    y = np.asarray(y_true, dtype=int).ravel()
    pa = np.asarray(proba_a, dtype=np.float64).ravel()
    pb = np.asarray(proba_b, dtype=np.float64).ravel()
    if not (len(y) == len(pa) == len(pb)):
        raise ValueError("y_true, proba_a, and proba_b must have equal length")

    fn_a = _default_metric_fn(metric, threshold_a)
    fn_b = _default_metric_fn(metric, threshold_b)
    val_a = float(fn_a(y, pa))
    val_b = float(fn_b(y, pb))
    obs_diff = val_a - val_b

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(random_state)
    diffs = np.empty(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        diffs[i] = fn_a(y[idx], pa[idx]) - fn_b(y[idx], pb[idx])

    alpha = 1.0 - confidence
    # Centered bootstrap null distribution for two-sided p-value with finite-sample correction.
    centered = diffs - obs_diff
    p_value = float((np.sum(np.abs(centered) >= abs(obs_diff) - 1e-12) + 1.0) / (n_bootstrap + 1.0))
    return {
        "metric": metric,
        "metric_a": val_a,
        "metric_b": val_b,
        "diff": float(obs_diff),
        "ci_low": float(np.nanpercentile(diffs, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.nanpercentile(diffs, 100.0 * (1.0 - alpha / 2.0))),
        "p_value": p_value,
        "n_bootstrap": int(n_bootstrap),
    }


def mcnemar_test(
    y_true: Sequence[int] | np.ndarray,
    pred_a: Sequence[int] | np.ndarray,
    pred_b: Sequence[int] | np.ndarray,
) -> Dict[str, Any]:
    """Paired McNemar's test comparing classification correctness of A vs B."""
    y = np.asarray(y_true, dtype=int).ravel()
    pa = np.asarray(pred_a, dtype=int).ravel()
    pb = np.asarray(pred_b, dtype=int).ravel()
    if not (len(y) == len(pa) == len(pb)):
        raise ValueError("y_true, pred_a, and pred_b must have equal length")

    correct_a = pa == y
    correct_b = pb == y
    n11 = int(np.sum(correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))
    n01 = int(np.sum(~correct_a & correct_b))
    n00 = int(np.sum(~correct_a & ~correct_b))
    discordant = n10 + n01

    if discordant == 0:
        return {
            "n11": n11,
            "n10": n10,
            "n01": n01,
            "n00": n00,
            "method": "exact_degenerate",
            "statistic": 0.0,
            "p_value": 1.0,
        }

    if discordant < 25:
        res = stats.binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided")
        return {
            "n11": n11,
            "n10": n10,
            "n01": n01,
            "n00": n00,
            "method": "exact_binomial",
            "statistic": float(min(n10, n01)),
            "p_value": float(res.pvalue),
        }

    chi2 = float(((abs(n10 - n01) - 1.0) ** 2) / discordant)
    p_value = float(stats.chi2.sf(chi2, df=1))
    return {
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "method": "chi2_continuity_corrected",
        "statistic": chi2,
        "p_value": p_value,
    }


def wilcoxon_cv_test(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
) -> Dict[str, Any]:
    """Paired two-sided Wilcoxon signed-rank test across CV folds or seeds."""
    a = np.asarray(scores_a, dtype=np.float64).ravel()
    b = np.asarray(scores_b, dtype=np.float64).ravel()
    if len(a) != len(b):
        raise ValueError("scores_a and scores_b must have equal length")
    diffs = a - b
    mean_diff = float(np.mean(diffs))
    if np.allclose(diffs, 0.0):
        return {"mean_diff": 0.0, "statistic": 0.0, "p_value": 1.0, "n_pairs": int(len(a))}
    res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {
        "mean_diff": mean_diff,
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_pairs": int(len(a)),
    }
