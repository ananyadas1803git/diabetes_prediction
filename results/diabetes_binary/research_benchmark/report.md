# Multi-Seed Research Benchmark Report

- Seeds: `[42, 43, 44, 45, 46]` (5 grouped, duplicate-safe splits)
- Reference model for paired tests: `default_xgboost`
- Bootstrap resamples: `1000`
- Runtime: `375.59 s`

## Aggregated Performance (Mean ± SD across seeds)

| Model | ROC-AUC | PR-AUC (AP) | F1 | MCC | Brier | Log-Loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| hist_gradient_boosting | 0.8296 ± 0.0016 | 0.4318 ± 0.0056 | 0.4718 ± 0.0030 | 0.3777 ± 0.0031 | 0.1746 ± 0.0010 | 0.5085 ± 0.0023 | 0.2370 ± 0.0025 |
| mlp | 0.8273 ± 0.0016 | 0.4250 ± 0.0055 | 0.4685 ± 0.0046 | 0.3739 ± 0.0053 | 0.0973 ± 0.0005 | 0.3142 ± 0.0013 | 0.0050 ± 0.0017 |
| default_xgboost | 0.8220 ± 0.0015 | 0.4179 ± 0.0049 | 0.4637 ± 0.0024 | 0.3678 ± 0.0035 | 0.1700 ± 0.0008 | 0.4970 ± 0.0017 | 0.2202 ± 0.0018 |
| logistic_regression | 0.8248 ± 0.0015 | 0.4129 ± 0.0045 | 0.4641 ± 0.0023 | 0.3688 ± 0.0024 | 0.1756 ± 0.0009 | 0.5237 ± 0.0021 | 0.2451 ± 0.0019 |
| random_forest | 0.8038 ± 0.0016 | 0.3750 ± 0.0036 | 0.4395 ± 0.0022 | 0.3373 ± 0.0033 | 0.1179 ± 0.0007 | 0.3874 ± 0.0047 | 0.0922 ± 0.0021 |

## Paired Significance Tests vs `default_xgboost` (seed 42)

| Model | Δ ROC-AUC (DeLong p) | Δ PR-AUC (boot p) | Δ F1 (boot p) | McNemar p |
|---|---:|---:|---:|---:|
| logistic_regression | +0.0032 (p=0.003387) | -0.0068 (p=0.04695) | +0.0033 (p=0.2198) | 1.038e-26 |
| random_forest | -0.0200 (p=3.281e-47) | -0.0417 (p=0.000999) | -0.0237 (p=0.000999) | 3.977e-30 |
| hist_gradient_boosting | +0.0076 (p=2.216e-20) | +0.0115 (p=0.000999) | +0.0097 (p=0.000999) | 2.02e-09 |
| mlp | +0.0068 (p=3.655e-13) | +0.0069 (p=0.01798) | +0.0123 (p=0.000999) | 0.002563 |
