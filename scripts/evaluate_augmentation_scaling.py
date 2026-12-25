#!/usr/bin/env python3
"""Subprocess-safe augmentation scaling & baseline comparison study.

Compares original training data against:
- Random minority oversampling
- Minority k-NN interpolation (SMOTE-style, implemented with scikit-learn NearestNeighbors)
- Upgraded continuous Gaussian DDPM (generated in an isolated PyTorch subprocess)

at matched positive sample counts (e.g., 200, 2000, 5000, 10000), using the
canonical grouped BRFSS2015 split, fixed scale_pos_weight, validation-only F1
thresholding, calibration metrics, and paired statistical tests (DeLong,
paired bootstrap, McNemar) versus the unaugmented baseline.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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
from sklearn.neighbors import NearestNeighbors
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.calibration import compute_calibration_metrics
from src.evaluation.statistical_tests import delong_test, mcnemar_test, paired_bootstrap_test
from src.evaluation.synthetic_fidelity import classifier_two_sample_test, distance_to_closest_record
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


def select_f1_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    prec, rec, thr = precision_recall_curve(y, p)
    denom = prec[:-1] + rec[:-1]
    f1s = np.divide(2 * prec[:-1] * rec[:-1], denom, out=np.zeros_like(denom), where=denom != 0)
    idx = int(np.argmax(f1s))
    return float(thr[idx]), float(f1s[idx])


def smote_like_sample(
    X_min: np.ndarray,
    n_samples: int,
    k_neighbors: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Generate synthetic minority rows by k-NN linear interpolation (SMOTE algorithm)."""
    rng = np.random.default_rng(random_state)
    nn = NearestNeighbors(n_neighbors=min(k_neighbors + 1, len(X_min)), n_jobs=-1).fit(X_min)
    _, neighbors = nn.kneighbors(X_min)
    anchors = rng.integers(0, len(X_min), size=n_samples)
    nbr_pick = rng.integers(1, neighbors.shape[1], size=n_samples)
    lam = rng.random((n_samples, 1))
    nbr_idx = neighbors[anchors, nbr_pick]
    return X_min[anchors] + lam * (X_min[nbr_idx] - X_min[anchors])


def generate_ddpm_raw_subprocess(
    max_samples: int,
    out_csv: Path,
    config_path: str,
    seed: int,
    epochs: int,
) -> dict[str, Any]:
    """Train continuous DDPM once in a separate process and save `max_samples` projected rows."""
    code = f"""
import json, logging, time, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, {str(REPO_ROOT)!r})
from src.diffusion.tabular_diffusion import TabularDiffusion
from src.preprocessing.preprocessor import DataPreprocessor
from src.utils.config import load_config
from src.utils.seed import set_seed

BINARY = {BINARY_FEATURES!r}
CATS = {ALLOWED_CATEGORIES!r}
BASE = {BASE_FEATURES!r}
cfg = load_config({str(REPO_ROOT / config_path)!r})
cfg['data']['random_state'] = {seed}
cfg['diffusion']['epochs'] = {epochs}
cfg['diffusion']['num_synthetic_samples'] = {max_samples}
set_seed({seed})
logger = logging.getLogger('ddpm_scale_gen')
logger.setLevel(logging.WARNING)
prep = DataPreprocessor(cfg, logger)
X_tr, _, _, y_tr, _, _, train_df, _, _ = prep.preprocess(str(Path({str(REPO_ROOT)!r}) / cfg['data']['raw_path']))
fnames = prep.get_feature_names()
unscaled = pd.DataFrame(prep.scaler.inverse_transform(train_df[fnames].to_numpy()), columns=fnames)
bmi_min, bmi_max = int(np.floor(unscaled['BMI'].min())), int(np.ceil(unscaled['BMI'].max()))
diff = TabularDiffusion(cfg, logger)
t0 = time.perf_counter()
diff.train(X_tr[y_tr == 1], fnames)
train_sec = time.perf_counter() - t0
t1 = time.perf_counter()
gen_scaled = diff.generate({max_samples}).to_numpy()
gen_sec = time.perf_counter() - t1
gen = pd.DataFrame(prep.scaler.inverse_transform(gen_scaled), columns=fnames)
for f in BINARY:
    gen[f] = (gen[f] >= 0.5).astype(int)
for f, allowed in CATS.items():
    gen[f] = np.rint(gen[f]).clip(min(allowed), max(allowed)).astype(int)
gen['BMI'] = np.rint(gen['BMI']).clip(bmi_min, bmi_max).astype(int)
out = Path({str(out_csv)!r})
out.parent.mkdir(parents=True, exist_ok=True)
gen[BASE].to_csv(out, index=False)
print(json.dumps({{'train_seconds': train_sec, 'gen_seconds': gen_sec, 'final_loss': diff.training_loss_history[-1]}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.startswith("{")][-1]
    return json.loads(last_line)


def metrics_dict(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, float]:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    cal = compute_calibration_metrics(y, p, n_bins=10)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "brier_score": float(cal["brier_score"]),
        "ece": float(cal["ece"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Augmentation scaling ablation study")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--counts", type=int, nargs="+", default=[200, 2000, 5000, 10000])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--output-dir", type=str, default="results/diabetes_binary/augmentation_scaling")
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(REPO_ROOT / args.config))
    seed = int(cfg["data"]["random_state"])
    set_seed(seed)
    logger = logging.getLogger("aug_scaling")
    logger.setLevel(logging.WARNING)

    max_count = max(args.counts)
    ddpm_csv = out_dir / f"ddpm_positive_pool_{max_count}.csv"
    print(f"Training continuous Gaussian DDPM in subprocess and generating {max_count} positive samples...")
    gen_meta = generate_ddpm_raw_subprocess(max_count, ddpm_csv, args.config, seed, args.epochs)
    print(f"DDPM done: {gen_meta}")

    prep = DataPreprocessor(cfg, logger)
    X_tr, X_va, X_te, y_tr, y_va, y_te, train_df, val_df, _ = prep.preprocess(str(REPO_ROOT / cfg["data"]["raw_path"]))
    fnames = prep.get_feature_names()
    target = cfg["data"]["target_column"]
    pos_mask = y_tr == 1
    X_pos = X_tr[pos_mask]
    spw = float(np.sum(y_tr == 0)) / float(np.sum(pos_mask))

    ddpm_raw_df = pd.read_csv(ddpm_csv)
    ddpm_eng = prep.apply_feature_engineering(ddpm_raw_df)
    ddpm_scaled_pool = prep.scaler.transform(ddpm_eng[fnames].to_numpy())

    # Precompute largest SMOTE-style pool in scaled space.
    smote_pool = smote_like_sample(X_pos, max_count, k_neighbors=5, random_state=seed)
    rng = np.random.default_rng(seed)
    ros_indices = rng.choice(len(X_pos), size=max_count, replace=True)
    ros_pool = X_pos[ros_indices]

    # Reference baseline (original only).
    base_model = XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", scale_pos_weight=spw, random_state=seed, n_jobs=-1
    ).fit(X_tr, y_tr)
    base_va_p = base_model.predict_proba(X_va)[:, 1]
    base_thr, _ = select_f1_threshold(y_va, base_va_p)
    base_te_p = base_model.predict_proba(X_te)[:, 1]
    base_pred = (base_te_p >= base_thr).astype(int)
    rows: list[dict[str, Any]] = [
        {
            "method": "original_only",
            "n_synthetic": 0,
            "threshold": base_thr,
            **metrics_dict(y_te, base_te_p, base_thr),
            "delta_roc_auc_vs_orig": 0.0,
            "delong_p_vs_orig": 1.0,
            "delta_pr_auc_vs_orig": 0.0,
            "pr_auc_boot_p_vs_orig": 1.0,
            "mcnemar_p_vs_orig": 1.0,
        }
    ]

    pools = {
        "random_oversampling": ros_pool,
        "smote_knn_interp": smote_pool,
        "continuous_ddpm": ddpm_scaled_pool,
    }
    for n_add in args.counts:
        for method, pool in pools.items():
            X_aug = np.vstack([X_tr, pool[:n_add]])
            y_aug = np.concatenate([y_tr, np.ones(n_add, dtype=y_tr.dtype)])
            # Keep scale_pos_weight fixed at original ratio to isolate row-addition effect.
            m = XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", scale_pos_weight=spw, random_state=seed, n_jobs=-1
            ).fit(X_aug, y_aug)
            va_p = m.predict_proba(X_va)[:, 1]
            thr, _ = select_f1_threshold(y_va, va_p)
            te_p = m.predict_proba(X_te)[:, 1]
            pred = (te_p >= thr).astype(int)
            dl = delong_test(y_te, te_p, base_te_p)
            pb = paired_bootstrap_test(y_te, te_p, base_te_p, metric="pr_auc", n_bootstrap=args.n_bootstrap, random_state=seed)
            mc = mcnemar_test(y_te, pred, base_pred)
            md = metrics_dict(y_te, te_p, thr)
            rows.append(
                {
                    "method": method,
                    "n_synthetic": n_add,
                    "threshold": thr,
                    **md,
                    "delta_roc_auc_vs_orig": dl["diff"],
                    "delong_p_vs_orig": dl["p_value"],
                    "delta_pr_auc_vs_orig": pb["diff"],
                    "pr_auc_boot_p_vs_orig": pb["p_value"],
                    "mcnemar_p_vs_orig": mc["p_value"],
                }
            )
            print(
                f"  {method:20s} n={n_add:5d} ROC={md['roc_auc']:.4f} (p={dl['p_value']:.3g}) "
                f"PR={md['pr_auc']:.4f} (p={pb['p_value']:.3g}) F1={md['f1']:.4f}"
            )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "augmentation_scaling_results.csv", index=False)

    # Fidelity/privacy on 2000-sample slice (or max_count if smaller).
    diag_n = min(2000, max_count)
    val_pos = X_va[y_va == 1]
    fidelity = {
        "ddpm_pool_meta": gen_meta,
        "diagnostic_sample_count": diag_n,
        "continuous_ddpm": {
            "c2st": classifier_two_sample_test(X_pos, ddpm_scaled_pool[:diag_n], random_state=seed),
            "dcr": distance_to_closest_record(X_pos, ddpm_scaled_pool[:diag_n], real_holdout=val_pos, random_state=seed),
        },
        "smote_knn_interp": {
            "c2st": classifier_two_sample_test(X_pos, smote_pool[:diag_n], random_state=seed),
            "dcr": distance_to_closest_record(X_pos, smote_pool[:diag_n], real_holdout=val_pos, random_state=seed),
        },
    }
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "counts": args.counts,
        "epochs": args.epochs,
        "seed": seed,
        "fixed_scale_pos_weight": spw,
        "fidelity_diagnostics": fidelity,
        "note": "Continuous Gaussian DDPM with post-hoc domain projection (not canonical mixed-type TabDDPM). SMOTE-style baseline uses k-NN linear interpolation via scikit-learn NearestNeighbors.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nSaved scaling results to {out_dir}")


if __name__ == "__main__":
    main()
