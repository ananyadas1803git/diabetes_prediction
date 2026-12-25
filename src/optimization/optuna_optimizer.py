import optuna
import numpy as np
import xgboost as xgb
from sklearn.metrics import get_scorer
from typing import Dict, Any
import logging


class OptunaXGBoostOptimizer:
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.optuna_trials = config['optimization'].get('optuna_trials', 20)
        self.search_space = config['optimization']['search_space']
        self.objective_metric = config['optimization'].get('objective_metric', 'roc_auc')
        self.random_state = config['data']['random_state']

    def _suggest_parameters(self, trial: optuna.Trial) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        for name, spec in self.search_space.items():
            if spec['type'] == 'int':
                params[name] = trial.suggest_int(name, spec['min'], spec['max'])
            elif spec['type'] == 'float':
                params[name] = trial.suggest_float(name, spec['min'], spec['max'])
            else:
                raise ValueError(f"Unsupported parameter type for {name}: {spec['type']}")
        params['objective'] = 'binary:logistic'
        params['random_state'] = self.random_state
        params['eval_metric'] = ['logloss', 'auc']
        params['verbosity'] = 0
        params['n_jobs'] = self.config['optimization'].get('n_jobs', 1)
        return params

    def _objective(
        self, trial: optuna.Trial, X_train: np.ndarray, y_train: np.ndarray,
        X_validation: np.ndarray, y_validation: np.ndarray,
    ) -> float:
        params = self._suggest_parameters(trial)
        pos_count = int(np.sum(y_train == 1))
        neg_count = int(np.sum(y_train == 0))
        if pos_count > 0:
            params['scale_pos_weight'] = float(neg_count) / pos_count
        else:
            params['scale_pos_weight'] = 1.0

        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train)
        return float(get_scorer(self.objective_metric)(model, X_validation, y_validation))

    def optimize(
        self, X_train: np.ndarray, y_train: np.ndarray,
        X_validation: np.ndarray, y_validation: np.ndarray,
    ) -> Dict[str, Any]:
        self.logger.info("Starting Optuna hyperparameter optimization")

        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )
        study.optimize(
            lambda trial: self._objective(trial, X_train, y_train, X_validation, y_validation),
            n_trials=self.optuna_trials,
        )

        best_params = study.best_params
        best_params['objective'] = 'binary:logistic'
        best_params['random_state'] = self.random_state
        if self.objective_metric == 'average_precision':
            best_params['eval_metric'] = ['logloss', 'aucpr']
        else:
            best_params['eval_metric'] = ['logloss', 'auc']
        best_params['verbosity'] = 0
        best_params['n_jobs'] = self.config['optimization'].get('n_jobs', 1)
        pos_count = int(np.sum(y_train == 1))
        neg_count = int(np.sum(y_train == 0))
        best_params['scale_pos_weight'] = float(neg_count) / pos_count if pos_count > 0 else 1.0

        self.logger.info(f"Optuna completed. Best {self.objective_metric}: {study.best_value:.4f}")
        self.logger.info(f"Best parameters: {best_params}")
        return best_params
