# Synthetic Augmentation Comparison (Fixed Continuous Gaussian DDPM)

## Method Identity

The project does **not** implement canonical mixed-type TabDDPM. `src/diffusion/tabular_diffusion.py` implements a **continuous Gaussian DDPM** (upgraded with sinusoidal timestep embeddings, `LayerNorm`/`SiLU` residual MLP, proper shuffled epoch mini-batching, and posterior variance clamping) with explicit post-hoc BRFSS domain projection. Do not describe these results as canonical TabDDPM.

## Test-Set Results (Seed 42, Validation-Selected F1 Thresholds)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC (AP) | MCC | Balanced Acc | Specificity | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original training data | 0.8104 | 0.3817 | 0.5815 | 0.4608 | 0.8214 | 0.4175 | 0.3633 | 0.7145 | 0.8475 | 0.1699 | 0.2196 |
| Continuous DDPM (+200 pos) | 0.8235 | 0.4011 | 0.5400 | 0.4603 | 0.8220 | 0.4187 | 0.3632 | 0.7047 | 0.8694 | 0.1708 | 0.2217 |

Validation thresholds: `0.655405` (original), `0.685999` (augmented). Both models share the fixed `scale_pos_weight = 6.177206` derived from original training labels.

## Statistical Significance Tests (Augmented vs. Original)

| Test | Difference | 95% CI | p-value | Interpretation |
|---|---:|---|---:|---|
| DeLong ROC-AUC | `+0.00055` | `[-0.00085, +0.00195]` | `0.4394` | Not significant |
| Paired bootstrap PR-AUC (1,000) | `+0.00123` | `[-0.00321, +0.00611]` | `0.5984` | Not significant |
| Paired bootstrap F1 (1,000) | `-0.00057` | `[-0.00546, +0.00447]` | `0.8192` | Not significant |
| McNemar (thresholded) | `n10=1512, n01=847` | — | `1.51e-42` | Reflects threshold shift (`0.655→0.686`), not ranking gain |

**Conclusion:** Adding 200 continuous Gaussian DDPM samples (<1% of the 21,207 real training positives) yields **no statistically significant improvement** in ROC-AUC, PR-AUC, or F1.

## Generation, Fidelity, Privacy & Utility Diagnostics

- **Runtime:** DDPM training `3.762 s` (50 epochs, batch 256, CPU); sampling `0.039 s` (200 samples); full experiment `74.714 s`.
- **Domain validity:** All 200 raw continuous samples violated all 21 binary/ordinal/integer constraints prior to projection (`4,200` violations); `0` invalid values remained after projection.
- **Marginal & correlation fidelity** (vs. real positive training rows):
  - Mean categorical TVD: `0.1213` (improved from `0.1312` pre-fix)
  - BMI KS statistic: `0.0728` (improved from `0.1108` pre-fix)
  - BMI Wasserstein distance: `1.3542` (improved from `1.4983` pre-fix)
  - Mean |Spearman correlation Δ|: `0.0907` (improved from `0.0967` pre-fix)
- **C2ST separability (5-fold LR AUC):** `0.7504 ± 0.0197` (synthetic samples remain distinguishable from real positives).
- **DCR privacy / memorization:** `0.0%` exact matches against 20,000 real train positives; median DCR ratio (synth/holdout) `0.9233`.
- **TSTR utility (200 synth positives vs. 21,207 real positives, LR):** ROC-AUC `0.7276` vs `0.8246` (gap `-0.0970`, reflecting both the small sample size and continuous DDPM fidelity gap).
- **Clinical sign checks:** `GenHlth↔PhysHlth` (`+0.2048`, expected +), `GenHlth↔DiffWalk` (`+0.0149`, expected +), `HighBP↔Age` (`-0.0687`, **wrong sign** on this 200-sample draw).

Reproduce with `.venv/bin/python scripts/evaluate_diffusion_augmentation.py`. Use `.venv/bin/python scripts/evaluate_augmentation_scaling.py` to test larger sample counts (`200`, `2000`, `5000`, `10000`) against random oversampling and SMOTE-style k-NN interpolation.
