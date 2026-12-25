# Baseline Evaluation: Diabetes Binary Health Indicators (Fixed Pipeline)

## Result status

Updated from the fixed preprocessing (`Age_group` binned using BRFSS ordinal codes `1–13`, explicit `zero_as_missing_columns: []`) and grouped, duplicate-safe split. Full-precision metrics and confusion counts are in `baseline_metrics.csv`; run metadata is in `baseline_evaluation_manifest.json` and `split_manifest.json`. Multi-seed results (`42–46`), statistical tests, calibration comparison, subgroup audit, and conflicting-label sensitivity are in `research_benchmark/report.md`.

Positive class: `Diabetes_binary = 1`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC (AP) | MCC | Balanced Accuracy | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7978 | 0.3679 | 0.6286 | 0.4642 | 0.8246 | 0.4107 | 0.3689 | 0.7269 | 0.8252 |
| Random Forest | 0.7947 | 0.3537 | 0.5721 | 0.4371 | 0.8014 | 0.3758 | 0.3339 | 0.7014 | 0.8307 |
| Default XGBoost | 0.8104 | 0.3817 | 0.5815 | 0.4608 | 0.8214 | 0.4175 | 0.3633 | 0.7145 | 0.8475 |

## Test confusion matrices (`[[TN, FP], [FN, TP]]`)

- Logistic Regression: `[[36032, 7635], [2626, 4444]]` (val threshold `0.619917`)
- Random Forest: `[[36275, 7392], [3025, 4045]]` (val threshold `0.411111`)
- Default XGBoost: `[[37007, 6660], [2959, 4111]]` (val threshold `0.655405`)

## Key Takeaways (Supported by 5-Seed Statistical Validation)

- Relative to Default XGBoost across 5 grouped seeds (`42–46`), **HistGradientBoosting** is significantly stronger (`ROC-AUC 0.8296 ± 0.0016`, `PR-AUC 0.4318 ± 0.0056`; seed 42 DeLong `p = 2.22e-20`, paired bootstrap PR-AUC `p = 0.001`).
- **MLP** achieves strong ranking and natural calibration (`ROC-AUC 0.8273 ± 0.0016`, raw `ECE 0.0050 ± 0.0017`).
- **Logistic Regression** achieves higher ROC-AUC than Default XGBoost (`0.8248 ± 0.0015` vs `0.8220 ± 0.0015`; seed 42 DeLong `p = 0.0034`) but slightly lower PR-AUC (`0.4129 ± 0.0045` vs `0.4179 ± 0.0049`; seed 42 boot `p = 0.047`).
- Class-weighted tree/linear models are **strongly miscalibrated** out of the box (`ECE 0.22–0.25`); validation-only **Platt sigmoid calibration** reduces Default XGBoost ECE from `0.2196` → `0.0041` (Brier `0.1699` → `0.0981`) with zero loss in ROC-AUC or PR-AUC.

Reproduce:
```bash
.venv/bin/python scripts/evaluate_baselines.py
.venv/bin/python scripts/run_research_benchmark.py --seeds 42 43 44 45 46
```
