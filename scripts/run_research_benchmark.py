#!/usr/bin/env python3
"""Multi-seed, leakage-safe research benchmark with statistical tests & calibration.

Run from the repository root:
    python scripts/run_research_benchmark.py --seeds 42 43 44 45 46
    python scripts/run_research_benchmark.py --seeds 42 43 --n-bootstrap 300  # faster check

Outputs written to results/diabetes_binary/research_benchmark/:
- per_seed_metrics.csv
- summary_mean_std.csv
- statistical_tests.json (DeLong, paired bootstrap, McNemar, Wilcoxon across seeds)
- calibration_comparison.csv
- subgroup_audit.csv (Sex, Age_group, Income, Education)
- conflicting_label_sensitivity.csv
- reliability_diagrams.png
- decision_curves.png
- report.md
- manifest.json
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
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
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.calibration import (
    calibrate_probabilities,
    compute_calibration_metrics,
    plot_decision_curves,
    plot_reliability_diagrams,
)
from src.evaluation.statistical_tests import (
    bootstrap_metric_ci,
    delong_test,
    mcnemar_test,
    paired_bootstrap_test,
    wilcoxon_cv_test,
)
from src.preprocessing.preprocessor import DataPreprocessor
from src.utils.config import load_config
from src.utils.seed import set_seed


def select_f1_threshold(y_true: np.ndarray, pos_proba: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, pos_proba)
    if not len(thresholds):
        return 0.5, 0.0
    denom = precision[:-1] + recall[:-1]
    f1_vals = np.divide(2 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom != 0)
    idx = int(np.argmax(f1_vals))
    return float(thresholds[idx]), float(f1_vals[idx])


def compute_all_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    cal = compute_calibration_metrics(y_true, proba, n_bins=10, strategy="uniform")
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "brier_score": float(cal["brier_score"]),
        "log_loss": float(cal["log_loss"]),
        "ece": float(cal["ece"]),
        "threshold": float(threshold),
    }


def build_models(seed: int, y_train: np.ndarray, include_mlp: bool = True) -> dict[str, tuple[Any, bool]]:
    """Return mapping `name -> (estimator, needs_sample_weight)`."""
    pos = int(np.sum(y_train == 1))
    neg = int(np.sum(y_train == 0))
    spw = float(neg) / pos if pos > 0 else 1.0

    models: dict[str, tuple[Any, bool]] = {
        "logistic_regression": (
            LogisticRegression(solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=seed),
            False,
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1),
            False,
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=seed),
            True,
        ),
        "default_xgboost": (
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=spw,
                random_state=seed,
                n_jobs=-1,
            ),
            False,
        ),
    }
    if include_mlp:
        models["mlp"] = (
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=30,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=seed,
            ),
            False,
        )

    try:
        import lightgbm as lgb

        models["lightgbm"] = (
            lgb.LGBMClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1),
            False,
        )
    except ImportError:
        pass

    try:
        from catboost import CatBoostClassifier

        models["catboost"] = (
            CatBoostClassifier(
                iterations=300,
                scale_pos_weight=spw,
                random_seed=seed,
                verbose=0,
            ),
            False,
        )
    except ImportError:
        pass

    return models


def subgroup_audit(
    test_unscaled: pd.DataFrame,
    y_test: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    model_name: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    pred = (proba >= threshold).astype(int)
    for col in ("Sex", "Age_group", "Income", "Education"):
        if col not in test_unscaled.columns:
            continue
        series = np.rint(test_unscaled[col].to_numpy()).astype(int)
        for val in sorted(np.unique(series)):
            mask = series == val
            n_g = int(np.sum(mask))
            pos_g = int(np.sum(y_test[mask] == 1))
            neg_g = n_g - pos_g
            if n_g < 20 or pos_g < 2 or neg_g < 2:
                continue
            tn, fp, fn, tp = confusion_matrix(y_test[mask], pred[mask], labels=[0, 1]).ravel()
            cal = compute_calibration_metrics(y_test[mask], proba[mask], n_bins=10)
            rows.append(
                {
                    "model": model_name,
                    "subgroup": col,
                    "value": int(val),
                    "n": n_g,
                    "positives": pos_g,
                    "prevalence": float(pos_g / n_g),
                    "roc_auc": float(roc_auc_score(y_test[mask], proba[mask])),
                    "pr_auc": float(average_precision_score(y_test[mask], proba[mask])),
                    "f1": float(f1_score(y_test[mask], pred[mask], zero_division=0)),
                    "recall": float(recall_score(y_test[mask], pred[mask], zero_division=0)),
                    "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
                    "brier_score": float(cal["brier_score"]),
                }
            )
    return pd.DataFrame(rows)


def conflicting_label_sensitivity(
    base_config: dict[str, Any],
    seed: int,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Compare full grouped split vs removing conflicting-label predictor groups."""
    raw_df = pd.read_csv(REPO_ROOT / base_config["data"]["raw_path"])
    target = base_config["data"]["target_column"]
    features = [c for c in raw_df.columns if c != target]
    group_ids = pd.MultiIndex.from_frame(raw_df[features]).factorize(sort=False)[0]
    conflict_groups = pd.DataFrame({"g": group_ids, "y": raw_df[target].to_numpy()}).groupby("g")["y"].nunique()
    conflicting = set(conflict_groups[conflict_groups > 1].index)
    clean_df = raw_df.loc[~pd.Series(group_ids).isin(conflicting).to_numpy()].reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for scenario, df_in in (("all_rows", raw_df), ("conflicting_groups_removed", clean_df)):
        cfg = copy.deepcopy(base_config)
        cfg["data"]["random_state"] = seed
        prep = DataPreprocessor(cfg, logger)
        # Split directly from DataFrame without rewriting the main split manifest.
        train_df, val_df, test_df = prep.split_train_validation_test(df_in)
        if cfg["preprocessing"]["handle_missing"]:
            train_df = prep.handle_missing_values(train_df, fit=True)
            val_df = prep.handle_missing_values(val_df, fit=False)
            test_df = prep.handle_missing_values(test_df, fit=False)
        train_df = prep.apply_feature_engineering(train_df)
        val_df = prep.apply_feature_engineering(val_df)
        test_df = prep.apply_feature_engineering(test_df)
        fcols = [c for c in train_df.columns if c != target]
        train_df = prep.scale_features(train_df, fit=True)
        val_df = prep.scale_features(val_df, fit=False)
        test_df = prep.scale_features(test_df, fit=False)

        X_tr, y_tr = train_df[fcols].to_numpy(), train_df[target].to_numpy()
        X_va, y_va = val_df[fcols].to_numpy(), val_df[target].to_numpy()
        X_te, y_te = test_df[fcols].to_numpy(), test_df[target].to_numpy()
        spw = float(np.sum(y_tr == 0)) / float(np.sum(y_tr == 1))
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=spw,
            random_state=seed,
            n_jobs=-1,
        ).fit(X_tr, y_tr)
        val_p = model.predict_proba(X_va)[:, 1]
        thr, _ = select_f1_threshold(y_va, val_p)
        test_p = model.predict_proba(X_te)[:, 1]
        m = compute_all_metrics(y_te, test_p, thr)
        rows.append(
            {
                "scenario": scenario,
                "total_rows": len(df_in),
                "conflicting_groups_count": len(conflicting) if scenario == "all_rows" else 0,
                "test_rows": len(y_te),
                "test_prevalence": float(np.mean(y_te)),
                **m,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed research benchmark with statistical validation")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--reference", type=str, default="default_xgboost")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--no-mlp", action="store_true")
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results/diabetes_binary/research_benchmark")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_config = load_config(str(REPO_ROOT / args.config))
    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("research_benchmark")
    logger.setLevel(logging.WARNING)

    per_seed_rows: list[dict[str, Any]] = []
    primary_seed = args.seeds[0]
    primary_y_val: np.ndarray | None = None
    primary_y_test: np.ndarray | None = None
    primary_test_unscaled: pd.DataFrame | None = None
    primary_val_probas: dict[str, np.ndarray] = {}
    primary_test_probas: dict[str, np.ndarray] = {}
    primary_thresholds: dict[str, float] = {}
    primary_preds: dict[str, np.ndarray] = {}
    split_records: list[dict[str, Any]] = []

    for seed in args.seeds:
        print(f"=== Running seed {seed} ===")
        set_seed(seed)
        cfg = copy.deepcopy(base_config)
        cfg["data"]["random_state"] = seed
        # Do not overwrite the canonical split_manifest.json on non-primary seeds.
        cfg["data"]["split_manifest_path"] = str(out_dir / f"split_manifest_seed_{seed}.json")
        prep = DataPreprocessor(cfg, logger)
        X_tr, X_va, X_te, y_tr, y_va, y_te, _, _, test_df = prep.preprocess(str(REPO_ROOT / cfg["data"]["raw_path"]))
        assert prep.split_manifest is not None
        split_records.append(
            {
                "seed": seed,
                "train_rows": len(y_tr),
                "val_rows": len(y_va),
                "test_rows": len(y_te),
                "overlaps": prep.split_manifest["cross_partition_duplicate_groups"],
            }
        )
        if seed == primary_seed:
            primary_y_val = y_va
            primary_y_test = y_te
            fcols = prep.get_feature_names()
            primary_test_unscaled = pd.DataFrame(
                prep.scaler.inverse_transform(test_df[fcols].to_numpy()), columns=fcols
            )

        models = build_models(seed, y_tr, include_mlp=not args.no_mlp)
        sample_weights = compute_sample_weight("balanced", y_tr)
        for name, (estimator, needs_sw) in models.items():
            t0 = time.perf_counter()
            if needs_sw:
                estimator.fit(X_tr, y_tr, sample_weight=sample_weights)
            else:
                estimator.fit(X_tr, y_tr)
            fit_seconds = time.perf_counter() - t0
            val_p = estimator.predict_proba(X_va)[:, 1]
            thr, val_f1 = select_f1_threshold(y_va, val_p)
            test_p = estimator.predict_proba(X_te)[:, 1]
            m = compute_all_metrics(y_te, test_p, thr)
            per_seed_rows.append(
                {
                    "seed": seed,
                    "model": name,
                    "fit_seconds": fit_seconds,
                    "val_f1_at_threshold": val_f1,
                    **m,
                }
            )
            if seed == primary_seed:
                primary_val_probas[name] = val_p
                primary_test_probas[name] = test_p
                primary_thresholds[name] = thr
                primary_preds[name] = (test_p >= thr).astype(int)
            print(f"  {name:24s} ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} F1={m['f1']:.4f} Brier={m['brier_score']:.4f} ECE={m['ece']:.4f}")

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(out_dir / "per_seed_metrics.csv", index=False)

    metric_cols = [
        "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "mcc", "balanced_accuracy", "specificity", "brier_score", "log_loss", "ece",
    ]
    summary_rows = []
    for model_name, grp in per_seed_df.groupby("model"):
        row: dict[str, Any] = {"model": model_name, "n_seeds": len(grp)}
        for col in metric_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        if primary_y_test is not None and model_name in primary_test_probas:
            for m_ci in ("roc_auc", "pr_auc", "f1", "mcc"):
                ci = bootstrap_metric_ci(
                    primary_y_test,
                    primary_test_probas[model_name],
                    metric=m_ci,
                    threshold=primary_thresholds[model_name],
                    n_bootstrap=args.n_bootstrap,
                    random_state=primary_seed,
                )
                row[f"{m_ci}_ci95_low_seed{primary_seed}"] = ci["ci_low"]
                row[f"{m_ci}_ci95_high_seed{primary_seed}"] = ci["ci_high"]
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows).sort_values("pr_auc_mean", ascending=False)
    summary_df.to_csv(out_dir / "summary_mean_std.csv", index=False)

    # Paired statistical significance tests vs reference model.
    ref_name = args.reference if args.reference in primary_test_probas else summary_df.iloc[0]["model"]
    stat_tests: dict[str, Any] = {"reference_model": ref_name, "primary_seed": primary_seed, "comparisons": {}}
    ref_df = per_seed_df[per_seed_df["model"] == ref_name].sort_values("seed")
    assert primary_y_test is not None and primary_y_val is not None
    for model_name in primary_test_probas:
        if model_name == ref_name:
            continue
        mod_df = per_seed_df[per_seed_df["model"] == model_name].sort_values("seed")
        comp: dict[str, Any] = {
            "delong_roc_auc": delong_test(primary_y_test, primary_test_probas[model_name], primary_test_probas[ref_name]),
            "paired_bootstrap_pr_auc": paired_bootstrap_test(
                primary_y_test,
                primary_test_probas[model_name],
                primary_test_probas[ref_name],
                metric="pr_auc",
                n_bootstrap=args.n_bootstrap,
                random_state=primary_seed,
            ),
            "paired_bootstrap_f1": paired_bootstrap_test(
                primary_y_test,
                primary_test_probas[model_name],
                primary_test_probas[ref_name],
                metric="f1",
                threshold_a=primary_thresholds[model_name],
                threshold_b=primary_thresholds[ref_name],
                n_bootstrap=args.n_bootstrap,
                random_state=primary_seed,
            ),
            "mcnemar": mcnemar_test(primary_y_test, primary_preds[model_name], primary_preds[ref_name]),
            "wilcoxon_across_seeds": {
                m_w: wilcoxon_cv_test(mod_df[m_w].to_numpy(), ref_df[m_w].to_numpy())
                for m_w in ("roc_auc", "pr_auc", "f1", "mcc")
            },
        }
        stat_tests["comparisons"][model_name] = comp
    (out_dir / "statistical_tests.json").write_text(json.dumps(stat_tests, indent=2) + "\n")

    # Calibration comparison (leakage-safe, fitted on primary validation only).
    cal_rows = []
    cal_plot_map: dict[str, np.ndarray] = {}
    for model_name in primary_test_probas:
        for method in ("none", "sigmoid", "isotonic", "temperature"):
            cal_va, cal_te, _ = calibrate_probabilities(
                primary_y_val, primary_val_probas[model_name], primary_test_probas[model_name], method=method
            )
            stats_te = compute_calibration_metrics(primary_y_test, cal_te, n_bins=10, strategy="uniform")
            cal_rows.append(
                {
                    "model": model_name,
                    "calibration_method": method,
                    "roc_auc": float(roc_auc_score(primary_y_test, cal_te)),
                    "pr_auc": float(average_precision_score(primary_y_test, cal_te)),
                    "brier_score": stats_te["brier_score"],
                    "log_loss": stats_te["log_loss"],
                    "ece": stats_te["ece"],
                    "mce": stats_te["mce"],
                }
            )
            if model_name == ref_name and method in ("none", "sigmoid", "isotonic"):
                cal_plot_map[f"{model_name} ({method})"] = cal_te
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(out_dir / "calibration_comparison.csv", index=False)

    # Plots: reliability diagrams & decision curves (calibrated sigmoid for fair clinical utility).
    dca_map = {}
    for m_name, te_p in primary_test_probas.items():
        _, cal_te, _ = calibrate_probabilities(primary_y_val, primary_val_probas[m_name], te_p, method="sigmoid")
        dca_map[f"{m_name} (sigmoid cal)"] = cal_te
    plot_reliability_diagrams(primary_y_test, cal_plot_map, out_dir / "reliability_diagrams.png")
    plot_decision_curves(primary_y_test, dca_map, out_dir / "decision_curves.png")

    # Subgroup audit on reference model.
    assert primary_test_unscaled is not None
    sg_df = subgroup_audit(primary_test_unscaled, primary_y_test, primary_test_probas[ref_name], primary_thresholds[ref_name], ref_name)
    sg_df.to_csv(out_dir / "subgroup_audit.csv", index=False)

    # Conflicting-label sensitivity check.
    sens_df = pd.DataFrame()
    if not args.skip_sensitivity:
        sens_df = conflicting_label_sensitivity(base_config, primary_seed, logger)
        sens_df.to_csv(out_dir / "conflicting_label_sensitivity.csv", index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": args.seeds,
        "reference_model": ref_name,
        "n_bootstrap": args.n_bootstrap,
        "splits": split_records,
        "runtime_seconds": time.perf_counter() - t_start,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Concise Markdown report.
    lines = [
        "# Multi-Seed Research Benchmark Report",
        "",
        f"- Seeds: `{args.seeds}` ({len(args.seeds)} grouped, duplicate-safe splits)",
        f"- Reference model for paired tests: `{ref_name}`",
        f"- Bootstrap resamples: `{args.n_bootstrap}`",
        f"- Runtime: `{manifest['runtime_seconds']:.2f} s`",
        "",
        "## Aggregated Performance (Mean ± SD across seeds)",
        "",
        "| Model | ROC-AUC | PR-AUC (AP) | F1 | MCC | Brier | Log-Loss | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f} | "
            f"{r['pr_auc_mean']:.4f} ± {r['pr_auc_std']:.4f} | {r['f1_mean']:.4f} ± {r['f1_std']:.4f} | "
            f"{r['mcc_mean']:.4f} ± {r['mcc_std']:.4f} | {r['brier_score_mean']:.4f} ± {r['brier_score_std']:.4f} | "
            f"{r['log_loss_mean']:.4f} ± {r['log_loss_std']:.4f} | {r['ece_mean']:.4f} ± {r['ece_std']:.4f} |"
        )
    lines.extend(["", f"## Paired Significance Tests vs `{ref_name}` (seed {primary_seed})", ""])
    lines.append("| Model | Δ ROC-AUC (DeLong p) | Δ PR-AUC (boot p) | Δ F1 (boot p) | McNemar p |")
    lines.append("|---|---:|---:|---:|---:|")
    for m_name, c in stat_tests["comparisons"].items():
        dl = c["delong_roc_auc"]
        pb_ap = c["paired_bootstrap_pr_auc"]
        pb_f1 = c["paired_bootstrap_f1"]
        mc = c["mcnemar"]
        lines.append(
            f"| {m_name} | {dl['diff']:+.4f} (p={dl['p_value']:.4g}) | "
            f"{pb_ap['diff']:+.4f} (p={pb_ap['p_value']:.4g}) | "
            f"{pb_f1['diff']:+.4f} (p={pb_f1['p_value']:.4g}) | {mc['p_value']:.4g} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"\nBenchmark complete! Artifacts saved to {out_dir}")


if __name__ == "__main__":
    main()
