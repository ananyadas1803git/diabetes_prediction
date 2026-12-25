"""
Main Pipeline Script for Diabetes Prediction Framework

This script orchestrates the complete pipeline:
1. Data preprocessing and EDA
2. Tabular diffusion data augmentation
3. Feature selection
4. TSO-HBA optimization
5. XGBoost model training
6. Model evaluation
7. SHAP explainability
8. Baseline comparisons
"""

import sys
from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
sys.path.insert(0, str(Path(__file__).parent))
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.seed import set_seed
from src.preprocessing.preprocessor import DataPreprocessor
from src.preprocessing.eda import EDAAnalyzer
from src.preprocessing.data_augmentation import DataAugmentation
from src.diffusion.tabular_diffusion import TabularDiffusion
from src.feature_selection.feature_selector import FeatureSelector
from src.optimization.tso_hba import TSOHBAOptimizer
from src.optimization.optuna_optimizer import OptunaXGBoostOptimizer
from src.models.xgboost_model import XGBoostModel
from src.evaluation.calibration import calibrate_probabilities
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.baseline_comparison import BaselineComparison
from src.evaluation.statistical_tests import bootstrap_metric_ci, delong_test, mcnemar_test, paired_bootstrap_test
from src.explainability.shap_explainer import SHAPExplainer
def main(config_path: str = "config.yaml", run_baselines: bool = False, optimizer_override: str | None = None):
    config = load_config(config_path)
    if optimizer_override:
        config['optimization']['optimizer_type'] = optimizer_override
    logger = setup_logger(
        "diabetes_predictor",
        level=config['logging']['level'],
        log_file=config['logging']['log_file'],
        format_string=config['logging']['format'],
    )
    if optimizer_override:
        logger.info(f"Overriding optimizer type with CLI argument: {optimizer_override}")
    logger.info("=" * 80)
    logger.info("Starting Diabetes Prediction Framework Pipeline")
    logger.info("=" * 80)
    set_seed(config['data']['random_state'])
    logger.info("Random seed: %d", config['data']['random_state'])
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: Data Preprocessing")
    logger.info("=" * 80)
    preprocessor = DataPreprocessor(config, logger)
    data_path = config['data']['raw_path']
    if not Path(data_path).exists():
        logger.error(f"Data file not found: {data_path}")
        logger.info(f"Please place the dataset at {data_path}")
        return
    (X_train, X_validation, X_test, y_train, y_validation, y_test,
     train_df, validation_df, test_df) = preprocessor.preprocess(
        input_path=data_path,
        output_path=config['data']['processed_path']
    )
    logger.info("Split manifest: %s", config['data'].get('split_manifest_path', 'results/split_manifest.json'))
    split_manifest = preprocessor.split_manifest or {}
    logger.info(
        "Duplicate groups: %s unique, %s repeated predictor rows, %s conflicting-label groups; cross-partition overlaps: %s",
        split_manifest.get('unique_predictor_groups'),
        split_manifest.get('duplicate_predictor_rows'),
        split_manifest.get('predictor_groups_with_conflicting_labels'),
        split_manifest.get('cross_partition_duplicate_groups'),
    )
    logger.info(
        "Partition sizes (train/validation/test): %d/%d/%d",
        len(y_train), len(y_validation), len(y_test),
    )
    feature_names = preprocessor.get_feature_names()
    logger.info(f"Features: {feature_names}")
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: Exploratory Data Analysis")
    logger.info("=" * 80)
    eda_analyzer = EDAAnalyzer(config, logger)
    eda_analyzer.run_full_eda(train_df)
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: Data Augmentation")
    logger.info("=" * 80)
    
    augmentation_method = config['data'].get('augmentation_method', 'diffusion')
    
    if augmentation_method == 'diffusion' and config['diffusion'].get('use_synthetic_augmentation', False):
        logger.info("Using Tabular Diffusion for data augmentation")
        diffusion_model = TabularDiffusion(config, logger)
        synthetic_train_data = X_train
        if config['diffusion'].get('generate_positive_synthetic_only', False):
            synthetic_train_data = X_train[y_train == 1]
            logger.info(
                "Training diffusion model on positive class samples only (%d rows).",
                synthetic_train_data.shape[0],
            )
        diffusion_model.train(synthetic_train_data, feature_names)
        num_samples = config['diffusion']['num_synthetic_samples']
        if config['diffusion'].get('generate_positive_synthetic_only', False):
            synthetic_df = diffusion_model.generate(num_samples, class_label=1)
        else:
            synthetic_df = diffusion_model.generate_balanced(num_samples // 2)
        diffusion_model.save_synthetic_data(synthetic_df, config['data']['synthetic_path'])
        X_train_final = np.vstack([X_train, synthetic_df[feature_names].values])
        synthetic_label_col = diffusion_model.target_column
        y_train_final = np.hstack([y_train, synthetic_df[synthetic_label_col].values])
        if config['data'].get('rebalance_strategy') == 'oversample_minority':
            logger.warning(
                "Skipping additional random oversampling after diffusion augmentation to avoid swamping "
                "synthetic rows with exact duplicates; imbalance is handled via scale_pos_weight."
            )
        logger.info(
            f"Using augmented training data: {X_train.shape[0]} original + {synthetic_df.shape[0]} synthetic = {X_train_final.shape[0]} total"
        )
    elif augmentation_method in ['smote', 'adasyn']:
        logger.info(f"Using {augmentation_method.upper()} for data augmentation")
        data_augmenter = DataAugmentation(config, logger)
        X_train_final, y_train_final = data_augmenter.fit_transform(X_train, y_train, feature_names)
        logger.info(
            f"Using augmented training data: {X_train.shape[0]} original + {X_train_final.shape[0] - X_train.shape[0]} synthetic = {X_train_final.shape[0]} total"
        )
    else:
        logger.info("Skipping synthetic data augmentation.")
        X_train_final, y_train_final = preprocessor.rebalance_data(X_train, y_train)
    imbalance_ratio = float(np.sum(y_train_final == 0)) / float(np.sum(y_train_final == 1)) if np.sum(y_train_final == 1) else 1.0
    logger.info(f"Computed scale_pos_weight={imbalance_ratio:.4f} for class imbalance handling")
    label_counts = dict(zip(*np.unique(y_train_final, return_counts=True)))
    logger.info(f"Training label counts after augmentation/rebalancing: {label_counts}")
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: Feature Selection")
    logger.info("=" * 80)
    feature_selector = FeatureSelector(config, logger)
    selected_features, _ = feature_selector.select_features(
        X_train, y_train, feature_names, method='ensemble'
    )
    logger.info(f"Selected features: {selected_features}")
    feature_report = feature_selector.generate_feature_report()
    report_path = Path(config['evaluation']['plots_path']) / "feature_selection_report.csv"
    feature_report.to_csv(report_path, index=False)
    logger.info(f"Feature selection report saved to {report_path}")

    use_all_features = config['model'].get('use_all_features_for_final_model', False)
    if use_all_features:
        logger.info("Configured to train the final model on all available features.")
        selected_features = feature_names
        X_train_selected = X_train_final
        X_validation_selected = X_validation
        X_test_selected = X_test
    else:
        selected_indices = [feature_names.index(f) for f in selected_features]
        X_train_selected = X_train_final[:, selected_indices]
        X_validation_selected = X_validation[:, selected_indices]
        X_test_selected = X_test[:, selected_indices]

    if config['evaluation'].get('validate_feature_selection', False):
        from sklearn.metrics import average_precision_score
        from xgboost import XGBClassifier

        logger.info("Selecting the feature set using the validation partition")
        fs_spw = imbalance_ratio
        eval_model = XGBClassifier(
            random_state=config['data']['random_state'],
            eval_metric='logloss',
            scale_pos_weight=fs_spw,
            n_jobs=-1,
        )
        eval_model.fit(X_train_final, y_train_final)
        all_proba = eval_model.predict_proba(X_validation)[:, 1]
        selected_model = XGBClassifier(
            random_state=config['data']['random_state'],
            eval_metric='logloss',
            scale_pos_weight=fs_spw,
            n_jobs=-1,
        )
        selected_model.fit(X_train_selected, y_train_final)
        selected_proba = selected_model.predict_proba(X_validation_selected)[:, 1]
        use_ap = config['optimization'].get('objective_metric') == 'average_precision'
        metric_label = "PR-AUC (AP)" if use_ap else "ROC-AUC"
        scorer = average_precision_score if use_ap else roc_auc_score
        all_score = scorer(y_validation, all_proba)
        selected_score = scorer(y_validation, selected_proba)
        logger.info(f"All-features validation {metric_label}: {all_score:.4f}")
        logger.info(f"Selected-features validation {metric_label}: {selected_score:.4f}")
        if not use_all_features and config['evaluation'].get('auto_select_feature_set', True):
            if all_score > selected_score:
                logger.info(
                    "All-features validation performance exceeds selected-features performance. "
                    "Using all features for final model."
                )
                selected_features = feature_names
                X_train_selected = X_train_final
                X_validation_selected = X_validation
                X_test_selected = X_test
            else:
                logger.info("Selected feature subset performs as well or better on validation.")

    logger.info("\n" + "=" * 80)
    optimizer_type = config['optimization'].get('optimizer_type', 'tso_hba')
    if optimizer_type == 'default':
        logger.info("STEP 5: Using Default XGBoost Parameters (No Optimization)")
        logger.info("=" * 80)
        # Use default XGBoost parameters
        best_params = {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'gamma': 0.0,
            'min_child_weight': 1,
            'subsample': 1.0,
            'colsample_bytree': 1.0,
            'reg_alpha': 0.0,
            'reg_lambda': 1.0
        }
        logger.info(f"Using default parameters: {best_params}")
    elif optimizer_type == 'optuna':
        logger.info("STEP 5: Optuna Hyperparameter Optimization")
        optimizer = OptunaXGBoostOptimizer(config, logger)
        logger.info("=" * 80)
        best_params = optimizer.optimize(
            X_train_selected, y_train_final, X_validation_selected, y_validation
        )
    else:
        logger.info("STEP 5: TSO-HBA Hyperparameter Optimization")
        optimizer = TSOHBAOptimizer(config, logger)
        logger.info("=" * 80)
        best_params = optimizer.optimize(
            X_train_selected, y_train_final, X_validation_selected, y_validation
        )
        if config['evaluation'].get('save_plots', True):
            plots_dir = Path(config['evaluation']['plots_path'])
            optimizer.plot_convergence_curve(str(plots_dir / "tso_hba_convergence_curve.png"))
            optimizer.plot_combined_convergence_curves(str(plots_dir / "combined_convergence_curve.png"))
    
    if "scale_pos_weight" not in best_params:
        best_params["scale_pos_weight"] = float(np.sum(y_train_final == 0)) / float(np.sum(y_train_final == 1)) if np.sum(y_train_final == 1) else 1.0
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: XGBoost Model Training")
    logger.info("=" * 80)
    xgboost_model = XGBoostModel(config, logger)
    X_train_fit, y_train_fit = X_train_selected, y_train_final
    sample_weight = None
    if config['model'].get('use_class_weight', False):
        class_weight = config['model'].get('class_weight', 'balanced')
        sample_weight = compute_sample_weight(class_weight, y_train_fit)
        best_params["scale_pos_weight"] = 1.0
        logger.info(
            "Using class-weighted sample weights with strategy=%s (scale_pos_weight reset to 1.0 to avoid double-weighting).",
            class_weight,
        )
    model = xgboost_model.train(
        X_train_fit, y_train_fit,
        params=best_params,
        feature_names=selected_features,
        sample_weight=sample_weight
    )

    calibration_cfg = config['model'].get('calibration', {})
    calibration_enabled = bool(calibration_cfg.get('enabled', False))
    calibration_method = calibration_cfg.get('method', 'sigmoid') if calibration_enabled else 'none'

    xgboost_model.model = model
    xgboost_model.save_model(config['model']['save_path'])
    if preprocessor.scaler is not None:
        import joblib
        joblib.dump(preprocessor.scaler, config['model']['scaler_path'])
        logger.info(f"Scaler saved to {config['model']['scaler_path']}")
    import joblib
    joblib.dump(feature_selector, config['model']['feature_selector_path'])
    logger.info(f"Feature selector saved to {config['model']['feature_selector_path']}")
    logger.info("\n" + "=" * 80)
    logger.info("STEP 7: Model Evaluation")
    logger.info("=" * 80)
    evaluator = ModelEvaluator(config, logger)
    y_val_proba_raw = model.predict_proba(X_validation_selected)
    y_test_proba_raw = model.predict_proba(X_test_selected)
    if calibration_enabled:
        logger.info("Applying leakage-safe validation-fitted probability calibration (%s)", calibration_method)
        cal_val_1, cal_test_1, _ = calibrate_probabilities(
            y_validation, y_val_proba_raw[:, 1], y_test_proba_raw[:, 1], method=calibration_method
        )
        y_val_proba = np.column_stack([1.0 - cal_val_1, cal_val_1])
        y_test_proba = np.column_stack([1.0 - cal_test_1, cal_test_1])
    else:
        y_val_proba = y_val_proba_raw
        y_test_proba = y_test_proba_raw
    threshold_method = config['evaluation'].get('threshold_method', 'youden')
    threshold_beta = config['evaluation'].get('threshold_beta', 1.0)
    threshold = evaluator.find_best_threshold(
        y_validation,
        y_val_proba,
        method=threshold_method,
        beta=threshold_beta,
    )
    logger.info(f"Tuned threshold from validation set ({threshold_method}, beta={threshold_beta}): {threshold:.4f}")
    run_manifest = dict(preprocessor.split_manifest or {})
    run_manifest.update({
        "optimizer": optimizer_type,
        "optimization_metric": config['optimization'].get('objective_metric'),
        "augmentation_method": augmentation_method,
        "random_seed": config['data']['random_state'],
        "calibration_method": calibration_method,
        "selected_features": selected_features,
        "selected_parameters": best_params,
        "validation_threshold_method": threshold_method,
        "validation_threshold": threshold,
    })
    manifest_path = Path(config['data'].get('run_manifest_path', 'results/run_manifest.json'))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n")
    logger.info("Run manifest saved to %s", manifest_path)

    y_test_pred = (y_test_proba[:, 1] >= threshold).astype(int)
    model_label = f"{optimizer_type.upper()} XGBoost" if optimizer_type != 'default' else "Default XGBoost"
    metrics = evaluator.evaluate_model(y_test, y_test_pred, y_test_proba, model_name=model_label)
    n_bootstrap = int(config['evaluation'].get('bootstrap_iterations', 500))
    bootstrap_cis = {}
    if n_bootstrap > 0:
        for m in ("roc_auc", "pr_auc", "f1", "mcc", "brier_score"):
            bootstrap_cis[m] = bootstrap_metric_ci(
                y_test,
                y_test_proba[:, 1],
                metric=m,
                threshold=threshold,
                n_bootstrap=n_bootstrap,
                random_state=config['data']['random_state'],
            )
    run_manifest["test_metrics"] = metrics
    run_manifest["test_confusion_counts"] = evaluator.compute_confusion_counts(y_test, y_test_pred)
    run_manifest["bootstrap_95_ci"] = bootstrap_cis
    manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n")
    logger.info("\n" + "=" * 80)
    logger.info("STEP 8: SHAP Explainability")
    logger.info("=" * 80)
    shap_explainer = SHAPExplainer(config, logger)
    shap_explainer.fit(model, X_test_selected, selected_features, y_explain=y_test)
    shap_explainer.generate_all_plots()
    importance_ranking = shap_explainer.get_feature_importance_ranking()
    logger.info("SHAP Feature Importance Ranking:")
    logger.info(importance_ranking.to_string())
    if run_baselines:
        logger.info("\n" + "=" * 80)
        logger.info("STEP 9: Baseline Model Comparisons")
        logger.info("=" * 80)
        baseline_comparison = BaselineComparison(config, logger)
        baseline_results = baseline_comparison.run_comparison(
            X_train_selected,
            y_train_final,
            X_test_selected,
            y_test,
            X_val=X_validation_selected,
            y_val=y_validation,
            threshold_method=threshold_method,
        )
        baseline_results[f'{optimizer_type}_xgboost'] = metrics
        comparison_df = evaluator.compare_models(
            baseline_results,
            save_path=str(Path(config['evaluation']['plots_path']) / "model_comparison.csv"),
        )
        logger.info("\nModel Comparison Results:")
        logger.info(comparison_df.to_string())
        evaluator.plot_comparison(baseline_results, metric='roc_auc')
        plot_curves = {
            name: (y_test, result['probabilities'])
            for name, result in baseline_comparison.results.items()
        }
        plot_curves[f'{optimizer_type}_xgboost'] = (y_test, y_test_proba)
        evaluator.plot_multiple_roc_curves(plot_curves)

        sig_tests = {}
        for b_name, b_res in baseline_comparison.results.items():
            b_proba = b_res['probabilities'][:, 1]
            sig_tests[b_name] = {
                "delong_roc_auc": delong_test(y_test, y_test_proba[:, 1], b_proba),
                "paired_bootstrap_pr_auc": paired_bootstrap_test(
                    y_test, y_test_proba[:, 1], b_proba, metric="pr_auc", n_bootstrap=n_bootstrap or 500,
                    random_state=config['data']['random_state'],
                ),
                "mcnemar": mcnemar_test(y_test, y_test_pred, b_res['predictions']),
            }
        run_manifest["baseline_significance_tests"] = sig_tests
        manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n")
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    logger.info(f"Final Model Metrics:")
    for metric, value in metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    logger.info(f"\nModel saved to: {config['model']['save_path']}")
    logger.info(f"Plots saved to: {config['evaluation']['plots_path']}")
    logger.info(f"SHAP explanations saved to: {config['explainability']['save_path']}")
    logger.info("\n" + "=" * 80)
    logger.info("To run the API: uvicorn api.main:app --reload")
    logger.info("To run the frontend: streamlit run frontend/app.py")
    logger.info("To run with Docker: docker-compose up --build")
    logger.info("=" * 80)
    return {
        "metrics": metrics,
        "threshold": float(threshold),
        "best_params": best_params,
        "selected_features": selected_features,
        "optimizer": optimizer_type,
        "augmentation_method": augmentation_method,
        "run_manifest_path": str(manifest_path),
    }
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diabetes Prediction Framework Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to configuration file")
    parser.add_argument("--baselines", action="store_true", help="Run baseline model comparisons")
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["tso_hba", "optuna", "default"],
        help="Override the optimizer type defined in config.yaml",
    )
    args = parser.parse_args()
    main(config_path=args.config, run_baselines=args.baselines, optimizer_override=args.optimizer)
