# Continuous Gaussian DDPM & TSO-HBA XGBoost Framework for Diabetes Prediction

A research-oriented machine learning framework combining standardized preprocessing, continuous Gaussian DDPM synthetic data augmentation (with explicit post-hoc BRFSS domain projection — **not** canonical mixed-type TabDDPM) alongside SMOTE and ADASYN baselines, hybrid Tuna Swarm Optimization–Honey Badger Algorithm (TSO-HBA) hyperparameter tuning, Optuna TPE comparison, calibration/clinical-utility analysis, statistical significance testing, and SHAP explainability on the BRFSS 2015 Diabetes Binary Health Indicators dataset.

## Features

- **Continuous Gaussian DDPM**: Generates synthetic positive-class patient rows with sinusoidal timestep embeddings and explicit post-hoc BRFSS domain projection (not canonical mixed-type TabDDPM)
- **Hybrid TSO-HBA & Optuna Optimization**: Normalized, bounded, elitist metaheuristic search with caching alongside Optuna TPE
- **Multi-Method Feature Selection**: Constant/correlation filtering, Mutual Information, RFE, and XGBoost importance with validation-set comparison
- **Statistical & Calibration Validation**: Multi-seed mean ± SD, 95% bootstrap CIs, DeLong, paired bootstrap, McNemar, Wilcoxon, Platt/isotonic/temperature calibration, DCA, subgroup audit, and conflicting-label sensitivity
- **Synthetic Fidelity & Privacy**: C2ST separability AUC, DCR memorization check, TSTR utility, and clinical sign checks
- **SHAP Explainability**: Stratified held-out global and local model interpretation
- **FastAPI Backend & Streamlit Frontend**: Interactive BRFSS 2015 prediction interface

## Project Structure

```text
diabetes_prediction/
├── api/                          # FastAPI backend (main.py, schema.py)
├── data/
│   ├── raw/                      # Original datasets (BRFSS 2015 & separate Pima CSV)
│   ├── processed/                # Preprocessed training splits
│   └── synthetic/                # Generated synthetic data
├── frontend/                     # Streamlit frontend (app.py)
├── models/                       # Saved model, scaler, and feature selector artifacts
├── results/
│   └── diabetes_binary/
│       ├── research_benchmark/   # 5-seed metrics, stats, calibration, DCA, subgroup audit
│       ├── tso_hba_audit/        # Budget-matched TSO-HBA vs Optuna vs Default XGBoost
│       ├── tabddpm_evaluation/   # Continuous Gaussian DDPM fidelity, privacy & tests
│       └── augmentation_scaling/ # DDPM vs SMOTE-style k-NN vs random oversampling
├── scripts/                      # Canonical reproducible experiment scripts
├── src/
│   ├── diffusion/                # Continuous Gaussian DDPM (tabular_diffusion.py)
│   ├── evaluation/               # Evaluator, baselines, stats, calibration, fidelity
│   ├── explainability/           # SHAP explainer (shap_explainer.py)
│   ├── feature_selection/        # Ensemble feature selector
│   ├── models/                   # XGBoost & stacking ensemble models
│   ├── optimization/             # TSO-HBA and Optuna optimizers
│   ├── preprocessing/            # Leak-free preprocessor, EDA, augmentation
│   └── utils/                    # Config, logger, seed helpers
├── tests/                        # Unit & integration tests
├── ablation_study.py             # Configurable ablation runner
├── config.yaml                   # Pipeline configuration
├── main.py                       # End-to-end pipeline entrypoint
└── requirements.txt              # Python dependencies
```

## Installation

### Prerequisites

- Python 3.11+
- Docker (optional, for containerized deployment)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd diabetes-predictor
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Use the included Diabetes Binary Health Indicators dataset at `data/raw/diabetes_binary_health_indicators_BRFSS2015.csv`.

## Usage

### Running the Complete Pipeline

```bash
python main.py
```

This will:
1. Load and preprocess the data
2. Perform exploratory data analysis
3. Generate synthetic data using diffusion model
4. Select optimal features
5. Tune XGBoost hyperparameters using the configured optimizer (Optuna by default)
6. Train the model
7. Evaluate performance
8. Generate SHAP explanations
9. Compare with baseline models

### Running the API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

API endpoints:
- `POST /predict` - Make predictions
- `GET /health` - Health check
- `GET /model-info` - Model information

### Running the Streamlit Frontend

```bash
streamlit run frontend/app.py
```

### Docker Deployment

```bash
docker-compose up --build
```

## Dataset and experiment split

The configured main experiment uses the full Diabetes Binary Health Indicators dataset
(`data/raw/diabetes_binary_health_indicators_BRFSS2015.csv`): 253,680 rows, 21 predictors,
and target `Diabetes_binary` (0 = no diabetes, 1 = diabetes). Pima and other BRFSS variants
are separate datasets and are not combined into this experiment.

The pipeline creates approximately 60/20/20 training, validation, and test partitions with
`StratifiedGroupKFold` and the configured seed. Rows with identical predictors are grouped
together even if their labels conflict; the split fails if any predictor group crosses a
partition boundary. Missing-value medians and the feature scaler are fitted on training rows
and then applied to validation and test. Augmentation and feature selection use training data;
the validation partition selects hyperparameters and the decision threshold. The test
partition is used for final evaluation only. Split row counts, class counts, duplicate-group
checks, seed, and source CSV SHA-256 are written to `results/diabetes_binary/split_manifest.json`.
The selected optimizer parameters and validation threshold are recorded in
`results/diabetes_binary/run_manifest.json` before test evaluation.

## Latest Verified Research Results (BRFSS 2015, 5 Grouped Seeds `42–46`)

All headline results below come from duplicate-safe `StratifiedGroupKFold` splits, train-only preprocessing, and validation-selected F1 thresholds (see `results/diabetes_binary/research_benchmark/report.md`, `baseline_evaluation.md`, and `tabddpm_evaluation/report.md`):

- **5-seed baseline leaderboard (mean ± SD):**
  - `HistGradientBoosting`: ROC-AUC `0.8296 ± 0.0016`, PR-AUC `0.4318 ± 0.0056`, F1 `0.4718 ± 0.0030` (DeLong `p = 2.22e-20` vs `default_xgboost` on seed 42)
  - `MLP`: ROC-AUC `0.8273 ± 0.0016`, PR-AUC `0.4250 ± 0.0055`, raw ECE `0.0050 ± 0.0017`
  - `LogisticRegression`: ROC-AUC `0.8248 ± 0.0015`, PR-AUC `0.4129 ± 0.0045`
  - `Default XGBoost`: ROC-AUC `0.8220 ± 0.0015`, PR-AUC `0.4179 ± 0.0049`, F1 `0.4637 ± 0.0024`
  - `RandomForest`: ROC-AUC `0.8038 ± 0.0016`, PR-AUC `0.3750 ± 0.0036`
- **Calibration:** Validation-fitted Platt `sigmoid` scaling reduces `default_xgboost` ECE from `0.2196` → `0.0041` (Brier `0.1699` → `0.0981`) with no ranking loss.
- **Continuous Gaussian DDPM (+200 positives, seed 42):** Δ ROC-AUC `+0.00055` (DeLong `p = 0.439`), Δ PR-AUC `+0.00123` (boot `p = 0.598`), Δ F1 `-0.00057` (boot `p = 0.819`) — **no statistically significant gain** at `n=200`.
- **Augmentation scaling (`n = 200, 2000, 5000, 10000`, seed 42, `augmentation_scaling/`):**
  - Scaling **continuous Gaussian DDPM** degrades XGBoost monotonically (`n=10,000`: ROC-AUC `0.8082`, `p = 1.3e-28↓`; PR-AUC `0.3810`, `p = 0.002↓`; C2ST `0.7689 ± 0.0196`, DCR ratio `0.925`).
  - **k-NN minority interpolation (SMOTE-style)** improves ranking significantly at `n=10,000` (ROC-AUC `0.8240`, `p = 0.00048↑`; PR-AUC `0.4225`, `p = 0.024↑`; C2ST `0.5027 ± 0.0272`, but tighter DCR ratio `0.297`).
- **Budget-matched XGBoost tuning (`240` fits each, seed 42, `tso_hba_audit/`):**
  - `default_xgboost`: Test ROC-AUC `0.8214`, PR-AUC `0.4175`, F1 `0.4608`
  - `project_tso_hba`: Test ROC-AUC `0.8297`, PR-AUC `0.4342`, F1 `0.4702` (`331.0 s`, `214` unique / `26` cached; early-stopped at iter `15` with `phase_counts = {tso: 15, hba: 0}`)
  - `optuna_tpe`: Test ROC-AUC `0.8296`, PR-AUC `0.4336`, F1 `0.4732` (`582.4 s`, `240` unique)

Reproduce the research suite:

```bash
python scripts/evaluate_baselines.py
python scripts/run_research_benchmark.py --seeds 42 43 44 45 46
python scripts/evaluate_diffusion_augmentation.py
python scripts/evaluate_augmentation_scaling.py
python scripts/compare_tso_hba.py
```

## Research Comparisons

The framework supports experimental comparison between:

1. Baseline XGBoost
2. TSO-HBA Optimized XGBoost
3. Diffusion-Augmented XGBoost
4. Proposed Diffusion + TSO-HBA Optimized XGBoost

## Configuration

Edit `config.yaml` to customize:
- Model hyperparameters
- Optimization settings
- Data paths
- Logging configuration

## Testing

Run unit tests:
```bash
pytest tests/
```

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{diabetes_predictor,
  title={Diffusion-Enhanced TSO-HBA Optimized XGBoost Framework for Early Diabetes Prediction},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/diabetes-predictor}
}
```

## Limitations & Scope

- **BRFSS 2015** is cross-sectional, self-reported survey data without external clinical cohort validation. Results should be interpreted as a retrospective tabular benchmark, not clinical diagnosis readiness.
- `TabularDiffusion` implements continuous Gaussian DDPM with post-hoc projection (not canonical mixed-type TabDDPM).
- On the seed-42 budget-matched tuning run (`240` fits), `TSOHBAOptimizer` early-stopped at iteration `15` (`phase_counts = {"tso": 15, "hba": 0}`).

## License

MIT License

## Acknowledgments

- CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015 Diabetes Health Indicators dataset
- Pima Indians Diabetes Dataset (NIDDK, kept separate from BRFSS experiments)
- XGBoost, scikit-learn, Optuna, PyTorch, and SHAP libraries

