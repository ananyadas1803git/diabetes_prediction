"""Unit tests for statistical tests, calibration/DCA, and synthetic fidelity/privacy."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.calibration import (
    calibrate_probabilities,
    compute_calibration_metrics,
    decision_curve_analysis,
)
from src.evaluation.statistical_tests import (
    bootstrap_metric_ci,
    delong_test,
    mcnemar_test,
    paired_bootstrap_test,
    wilcoxon_cv_test,
)
from src.evaluation.synthetic_fidelity import (
    check_brfss_domain_consistency,
    classifier_two_sample_test,
    distance_to_closest_record,
    evaluate_tstr_utility,
)


def test_delong_identical_and_better_models():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=500)
    strong = np.clip(y * 0.7 + rng.normal(0.15, 0.18, size=500), 0.01, 0.99)
    weak = np.clip(rng.uniform(0.0, 1.0, size=500), 0.01, 0.99)

    same = delong_test(y, strong, strong)
    assert same["diff"] == pytest.approx(0.0)
    assert same["p_value"] == pytest.approx(1.0)

    diff = delong_test(y, strong, weak)
    assert diff["diff"] > 0.2
    assert diff["p_value"] < 1e-6
    assert diff["ci_low"] < diff["diff"] < diff["ci_high"]


def test_bootstrap_ci_and_paired_test():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=400)
    p_a = np.clip(y * 0.65 + rng.normal(0.15, 0.2, size=400), 0.01, 0.99)
    p_b = np.clip(rng.uniform(0, 1, size=400), 0.01, 0.99)

    ci = bootstrap_metric_ci(y, p_a, metric="pr_auc", n_bootstrap=200, random_state=42)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]

    paired = paired_bootstrap_test(y, p_a, p_b, metric="pr_auc", n_bootstrap=200, random_state=42)
    assert paired["diff"] > 0
    assert paired["p_value"] < 0.05


def test_mcnemar_exact_and_chi2():
    y = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 0])
    assert mcnemar_test(y, y, y)["p_value"] == pytest.approx(1.0)

    # Small discordant count triggers exact binomial.
    b = y.copy()
    b[0] = 0
    b[1] = 0
    res_small = mcnemar_test(y, y, b)
    assert res_small["method"] == "exact_binomial"
    assert res_small["n10"] == 2 and res_small["n01"] == 0

    # Large discordant count triggers continuity-corrected chi2.
    y_lg = np.zeros(100, dtype=int)
    a_lg = np.zeros(100, dtype=int)
    b_lg = np.ones(100, dtype=int)
    res_lg = mcnemar_test(y_lg, a_lg, b_lg)
    assert res_lg["method"] == "chi2_continuity_corrected"
    assert res_lg["p_value"] < 1e-6


def test_wilcoxon_cv_test():
    res_same = wilcoxon_cv_test([0.8, 0.81, 0.82], [0.8, 0.81, 0.82])
    assert res_same["p_value"] == pytest.approx(1.0)

    res_diff = wilcoxon_cv_test([0.82, 0.83, 0.84, 0.85, 0.86, 0.87], [0.75, 0.76, 0.77, 0.78, 0.79, 0.80])
    assert res_diff["mean_diff"] > 0
    assert res_diff["p_value"] < 0.05


def test_calibration_and_dca():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=800)
    raw = np.clip(y * 0.4 + 0.35 + rng.normal(0, 0.1, size=800), 0.01, 0.99)
    # Deliberately miscalibrate by shifting upward.
    shifted_val = np.clip(raw[:400] ** 0.3, 0.01, 0.99)
    shifted_test = np.clip(raw[400:] ** 0.3, 0.01, 0.99)
    y_val, y_test = y[:400], y[400:]

    raw_stats = compute_calibration_metrics(y_test, shifted_test)
    assert raw_stats["brier_score"] > 0
    assert 0.0 <= raw_stats["ece"] <= 1.0

    for method in ("sigmoid", "isotonic", "temperature"):
        _, cal_test, _ = calibrate_probabilities(y_val, shifted_val, shifted_test, method=method)
        cal_stats = compute_calibration_metrics(y_test, cal_test)
        assert cal_stats["brier_score"] < raw_stats["brier_score"]

    dca = decision_curve_analysis(y_test, shifted_test, thresholds=[0.1, 0.3, 0.5])
    assert len(dca) == 3
    assert (dca["net_benefit_treat_none"] == 0.0).all()


def test_synthetic_fidelity_c2st_dcr_tstr_and_domain():
    rng = np.random.default_rng(123)
    real = rng.normal(0, 1, size=(300, 4))
    synth_same = rng.normal(0, 1, size=(200, 4))
    synth_shift = rng.normal(2.5, 1, size=(200, 4))

    c2st_same = classifier_two_sample_test(real, synth_same, random_state=42)
    c2st_shift = classifier_two_sample_test(real, synth_shift, random_state=42)
    assert 0.35 <= c2st_same["c2st_roc_auc_mean"] <= 0.65
    assert c2st_shift["c2st_roc_auc_mean"] > 0.95

    dcr_exact = distance_to_closest_record(real, real[:50], real_holdout=synth_same, random_state=42)
    assert dcr_exact["synth_exact_match_rate"] == pytest.approx(1.0)

    X_neg = rng.normal(-1.0, 1.0, size=(200, 4))
    X_pos = rng.normal(1.0, 1.0, size=(100, 4))
    X_tr = np.vstack([X_neg, X_pos])
    y_tr = np.concatenate([np.zeros(200, dtype=int), np.ones(100, dtype=int)])
    X_te = np.vstack([rng.normal(-1.0, 1.0, size=(100, 4)), rng.normal(1.0, 1.0, size=(50, 4))])
    y_te = np.concatenate([np.zeros(100, dtype=int), np.ones(50, dtype=int)])
    tstr = evaluate_tstr_utility(X_tr, y_tr, rng.normal(1.0, 1.0, size=(100, 4)), X_te, y_te, random_state=42)
    assert tstr["tstr_pos_replaced_logreg_roc_auc"] > 0.90

    df_ok = pd.DataFrame({
        "HighBP": [0, 1, 1, 0],
        "GenHlth": [1, 3, 5, 2],
        "PhysHlth": [0, 5, 20, 1],
        "DiffWalk": [0, 0, 1, 0],
        "Age": [2, 6, 11, 3],
    })
    dc = check_brfss_domain_consistency(df_ok, ["HighBP", "DiffWalk"], {"GenHlth": [1, 2, 3, 4, 5]})
    assert dc["total_invalid_values"] == 0
    assert dc["clinical_sign_checks"]["spearman_GenHlth_PhysHlth"]["positive_as_expected"] is True
