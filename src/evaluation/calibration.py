"""Probability calibration metrics, leakage-safe calibrators, and Decision Curve Analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def _clip_proba(proba: Sequence[float] | np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(proba, dtype=np.float64).ravel()
    return np.clip(arr, eps, 1.0 - eps)


def compute_calibration_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_proba: Sequence[float] | np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> Dict[str, Any]:
    """Compute Brier score, log-loss, ECE, MCE, and reliability-bin summary."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = _clip_proba(y_proba, eps=1e-15)
    n = len(y)
    if n == 0:
        raise ValueError("Empty labels passed to compute_calibration_metrics")

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 2:
            edges = np.array([0.0, 1.0])
    else:
        raise ValueError(f"Unsupported binning strategy: {strategy!r}")

    bin_ids = np.digitize(p, edges[1:-1], right=False)
    prob_true: list[float] = []
    prob_pred: list[float] = []
    counts: list[int] = []
    ece = 0.0
    mce = 0.0

    for b in range(len(edges) - 1):
        mask = bin_ids == b
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_y = float(np.mean(y[mask]))
        mean_p = float(np.mean(p[mask]))
        gap = abs(mean_y - mean_p)
        ece += (cnt / n) * gap
        mce = max(mce, gap)
        prob_true.append(mean_y)
        prob_pred.append(mean_p)
        counts.append(cnt)

    return {
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": float(ece),
        "mce": float(mce),
        "n_bins": int(n_bins),
        "strategy": strategy,
        "prob_true": prob_true,
        "prob_pred": prob_pred,
        "counts": counts,
    }


def calibrate_probabilities(
    y_val: Sequence[int] | np.ndarray,
    val_proba: Sequence[float] | np.ndarray,
    test_proba: Sequence[float] | np.ndarray,
    method: str = "sigmoid",
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Fit a post-hoc probability calibrator on validation predictions only.

    Returns `(calibrated_val_proba, calibrated_test_proba, calibrator)`.
    """
    yv = np.asarray(y_val, dtype=int).ravel()
    pv = _clip_proba(val_proba)
    pt = _clip_proba(test_proba)

    if method == "none":
        return pv, pt, None
    if method == "sigmoid":
        # Platt scaling on logit-transformed probabilities.
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(logit(pv).reshape(-1, 1), yv)
        return (
            lr.predict_proba(logit(pv).reshape(-1, 1))[:, 1],
            lr.predict_proba(logit(pt).reshape(-1, 1))[:, 1],
            lr,
        )
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(pv, yv)
        return iso.predict(pv), iso.predict(pt), iso
    if method == "temperature":
        # Simple 1-parameter temperature scaling in logit space.
        from scipy.optimize import minimize_scalar

        logits_v = logit(pv)

        def nll(temp: float) -> float:
            return float(log_loss(yv, np.clip(expit(logits_v / temp), 1e-15, 1.0 - 1e-15), labels=[0, 1]))

        opt = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
        t_opt = float(opt.x)
        return expit(logits_v / t_opt), expit(logit(pt) / t_opt), {"temperature": t_opt}
    raise ValueError(f"Unsupported calibration method: {method!r}")


def decision_curve_analysis(
    y_true: Sequence[int] | np.ndarray,
    y_proba: Sequence[float] | np.ndarray,
    thresholds: Optional[Sequence[float] | np.ndarray] = None,
) -> pd.DataFrame:
    """Compute Net Benefit across probability thresholds for clinical utility."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(y_proba, dtype=np.float64).ravel()
    n = len(y)
    prevalence = float(np.mean(y))
    grid = np.linspace(0.01, 0.80, 80) if thresholds is None else np.asarray(thresholds, dtype=np.float64)

    rows = []
    for pt in grid:
        if pt <= 0.0 or pt >= 1.0:
            continue
        odds = pt / (1.0 - pt)
        pred = p >= pt
        tp = float(np.sum((pred) & (y == 1)))
        fp = float(np.sum((pred) & (y == 0)))
        nb_model = (tp / n) - (fp / n) * odds
        nb_all = prevalence - (1.0 - prevalence) * odds
        rows.append(
            {
                "threshold": float(pt),
                "net_benefit_model": float(nb_model),
                "net_benefit_treat_all": float(nb_all),
                "net_benefit_treat_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


def plot_reliability_diagrams(
    y_true: Sequence[int] | np.ndarray,
    models_proba: Mapping[str, Sequence[float] | np.ndarray],
    save_path: str | Path,
    n_bins: int = 10,
) -> None:
    """Plot reliability diagrams (calibration curves) for one or more models."""
    fig, (ax_cal, ax_hist) = plt.subplots(
        2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfectly calibrated")
    for name, proba in models_proba.items():
        stats = compute_calibration_metrics(y_true, proba, n_bins=n_bins, strategy="uniform")
        label = f"{name} (Brier={stats['brier_score']:.4f}, ECE={stats['ece']:.4f})"
        ax_cal.plot(stats["prob_pred"], stats["prob_true"], marker="o", linewidth=1.8, label=label)
        ax_hist.hist(np.asarray(proba).ravel(), bins=20, range=(0, 1), histtype="step", linewidth=1.5, label=name)

    ax_cal.set_ylabel("Observed Positive Fraction")
    ax_cal.set_title("Reliability Diagram (Calibration Curves)")
    ax_cal.legend(loc="best", fontsize=9)
    ax_cal.grid(True, alpha=0.3)

    ax_hist.set_xlabel("Predicted Probability")
    ax_hist.set_ylabel("Count")
    ax_hist.grid(True, alpha=0.3)

    fig.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_decision_curves(
    y_true: Sequence[int] | np.ndarray,
    models_proba: Mapping[str, Sequence[float] | np.ndarray],
    save_path: str | Path,
    thresholds: Optional[Sequence[float] | np.ndarray] = None,
) -> None:
    """Plot Decision Curve Analysis comparing net benefit against Treat-All / Treat-None."""
    fig, ax = plt.subplots(figsize=(9, 6))
    treat_all_plotted = False
    for name, proba in models_proba.items():
        dca = decision_curve_analysis(y_true, proba, thresholds=thresholds)
        ax.plot(dca["threshold"], dca["net_benefit_model"], linewidth=2, label=name)
        if not treat_all_plotted:
            ax.plot(dca["threshold"], dca["net_benefit_treat_all"], "k--", linewidth=1.2, label="Treat all")
            ax.plot(dca["threshold"], dca["net_benefit_treat_none"], "k:", linewidth=1.2, label="Treat none")
            treat_all_plotted = True

    prevalence = float(np.mean(np.asarray(y_true, dtype=int)))
    ax.set_ylim(-0.05, max(0.10, prevalence + 0.05))
    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title("Decision Curve Analysis (Clinical Utility)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
