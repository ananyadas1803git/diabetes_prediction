"""Hybrid Tuna Swarm Optimization - Honey Badger Algorithm (TSO-HBA) optimizer.

Operates internally in normalized [0, 1]^d coordinates so wide-range integer
hyperparameters (e.g., n_estimators) do not dominate narrow continuous ones
(e.g., learning_rate). Public methods accept and return raw search-space vectors.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from sklearn.metrics import get_scorer
from tqdm import tqdm


class TSOHBAOptimizer:
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config
        self.logger = logger
        opt_cfg = config["optimization"]
        self.population_size = int(opt_cfg["population_size"])
        self.max_iterations = int(opt_cfg["max_iterations"])
        self.early_stopping_rounds = int(opt_cfg["early_stopping_rounds"])
        self.convergence_threshold = float(opt_cfg["convergence_threshold"])
        self.search_space = opt_cfg["search_space"]
        self.objective_metric = opt_cfg.get("objective_metric", "average_precision")
        self.random_state = int(config["data"].get("random_state", 42))
        self.rng = np.random.default_rng(self.random_state)

        self.param_names = list(self.search_space.keys())
        self.lower_bounds = np.array([float(self.search_space[k]["min"]) for k in self.param_names], dtype=float)
        self.upper_bounds = np.array([float(self.search_space[k]["max"]) for k in self.param_names], dtype=float)
        self.ranges = np.where(
            self.upper_bounds > self.lower_bounds, self.upper_bounds - self.lower_bounds, 1.0
        )

        self.best_solution: Optional[np.ndarray] = None
        self.best_fitness: float = -np.inf
        self.convergence_history: List[float] = []
        self.tso_convergence_history: List[Optional[float]] = []
        self.hba_convergence_history: List[Optional[float]] = []
        self.phase_history: List[str] = []
        self.no_improvement_count: int = 0
        self._eval_cache: Dict[Tuple[Any, ...], float] = {}
        self.total_evaluations: int = 0
        self.cache_hits: int = 0

    def _to_unit(self, array: np.ndarray) -> np.ndarray:
        return np.clip((array - self.lower_bounds) / self.ranges, 0.0, 1.0)

    def _from_unit(self, unit_array: np.ndarray) -> np.ndarray:
        return self.lower_bounds + np.clip(unit_array, 0.0, 1.0) * self.ranges

    def _initialize_population(self) -> np.ndarray:
        population = np.empty((self.population_size, len(self.param_names)), dtype=float)
        for j, param_name in enumerate(self.param_names):
            spec = self.search_space[param_name]
            if spec["type"] == "int":
                population[:, j] = self.rng.integers(int(spec["min"]), int(spec["max"]) + 1, size=self.population_size)
            else:
                population[:, j] = self.rng.uniform(float(spec["min"]), float(spec["max"]), size=self.population_size)
        return population

    def _decode_solution(self, solution: np.ndarray) -> Dict[str, Any]:
        clipped = self._clip_to_search_space(np.asarray(solution, dtype=float).reshape(1, -1))[0]
        params: Dict[str, Any] = {}
        for i, param_name in enumerate(self.param_names):
            spec = self.search_space[param_name]
            if spec["type"] == "int":
                params[param_name] = int(np.clip(np.round(clipped[i]), int(spec["min"]), int(spec["max"])))
            else:
                params[param_name] = float(clipped[i])
        return params

    def _cache_key(self, params: Dict[str, Any]) -> Tuple[Any, ...]:
        key_items = []
        for name in self.param_names:
            val = params[name]
            key_items.append(val if isinstance(val, int) else round(float(val), 6))
        return tuple(key_items)

    def _evaluate_fitness(
        self,
        solution: np.ndarray,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_validation: np.ndarray,
        y_validation: np.ndarray,
    ) -> float:
        params = self._decode_solution(solution)
        self.total_evaluations += 1
        key = self._cache_key(params)
        if key in self._eval_cache:
            self.cache_hits += 1
            return self._eval_cache[key]

        pos_count = int(np.sum(y_train == 1))
        neg_count = int(np.sum(y_train == 0))
        params.setdefault("scale_pos_weight", float(neg_count) / pos_count if pos_count > 0 else 1.0)
        eval_metric = "aucpr" if self.objective_metric == "average_precision" else "logloss"
        model = xgb.XGBClassifier(
            **params,
            objective="binary:logistic",
            random_state=self.random_state,
            eval_metric=eval_metric,
            verbosity=0,
            n_jobs=self.config["optimization"].get("n_jobs", 1),
        )
        try:
            model.fit(X_train, y_train)
            fitness = float(get_scorer(self.objective_metric)(model, X_validation, y_validation))
        except Exception as exc:
            self.logger.error("Fitness evaluation failed for params %s: %s", params, exc)
            raise
        self._eval_cache[key] = fitness
        return fitness

    def _clip_to_search_space(self, population: np.ndarray) -> np.ndarray:
        clipped = np.array(population, dtype=float, copy=True)
        for i in range(len(self.param_names)):
            clipped[:, i] = np.clip(clipped[:, i], self.lower_bounds[i], self.upper_bounds[i])
        return clipped

    def _tuna_swarm_phase(self, population: np.ndarray, best_position: np.ndarray, iteration: int) -> np.ndarray:
        """Bounded TSO spiral & parabolic foraging in normalized [0, 1]^d coordinates."""
        pop_u = self._to_unit(population)
        best_u = self._to_unit(best_position)
        new_pop_u = np.empty_like(pop_u)

        t = float(iteration) / max(1, self.max_iterations)
        a_const = 0.7
        alpha1 = a_const + (1.0 - a_const) * t
        alpha2 = (1.0 - a_const) * (1.0 - t)
        p_decay = (1.0 - t) ** max(t, 1e-6)
        n_pop, n_dim = pop_u.shape

        for i in range(n_pop):
            if self.rng.random() < 0.5:
                # Spiral foraging with bounded, decaying amplitude (prevents exp blowup).
                b = self.rng.uniform(-1.0, 1.0, size=n_dim)
                beta = np.exp(b * (1.0 - t)) * np.cos(2.0 * np.pi * b)
                if self.rng.random() < 0.5:
                    target = self.rng.random(size=n_dim) if self.rng.random() < (1.0 - t) else best_u
                else:
                    leader = pop_u[i - 1] if i > 0 else best_u
                    target = leader
                new_pop_u[i] = alpha1 * (target + beta * np.abs(target - pop_u[i])) + alpha2 * pop_u[i]
            else:
                # Parabolic foraging around the best solution.
                tf = 1.0 if self.rng.random() < 0.5 else -1.0
                if self.rng.random() < 0.5:
                    new_pop_u[i] = best_u + self.rng.random(size=n_dim) * (best_u - pop_u[i]) + tf * (p_decay ** 2) * (best_u - pop_u[i])
                else:
                    new_pop_u[i] = tf * (p_decay ** 2) * pop_u[i]

        return self._clip_to_search_space(self._from_unit(new_pop_u))

    def _honey_badger_phase(self, population: np.ndarray, best_position: np.ndarray, iteration: int) -> np.ndarray:
        """HBA digging & honey phases in normalized [0, 1]^d coordinates."""
        pop_u = self._to_unit(population)
        best_u = self._to_unit(best_position)
        new_pop_u = np.empty_like(pop_u)

        t = float(iteration) / max(1, self.max_iterations)
        alpha = 2.0 * np.exp(-t)
        beta_hba = 6.0
        n_pop, n_dim = pop_u.shape
        eps = 1e-12

        for i in range(n_pop):
            partner = pop_u[(i + 1) % n_pop]
            d_best = best_u - pop_u[i]
            source_strength = np.sum((pop_u[i] - partner) ** 2)
            distance_sq = np.sum(d_best ** 2) + eps
            intensity = float(np.clip(source_strength / (4.0 * np.pi * distance_sq), 0.0, 1.0))
            flag = 1.0 if self.rng.random() < 0.5 else -1.0
            r = self.rng.random(size=n_dim)

            if self.rng.random() < 0.5:
                # Digging phase
                new_pop_u[i] = (
                    best_u
                    + flag * beta_hba * intensity * best_u * 0.1
                    + flag * self.rng.random() * alpha * d_best * np.abs(np.cos(2.0 * np.pi * r) * (1.0 - np.cos(2.0 * np.pi * r)))
                )
            else:
                # Honey phase
                new_pop_u[i] = best_u + flag * r * alpha * d_best

        return self._clip_to_search_space(self._from_unit(new_pop_u))

    def _adaptive_switching(self, iteration: int, fitness: float, previous_fitness: float) -> str:
        """Select exploration ('tso') vs exploitation ('hba') based on progress & stagnation."""
        if iteration < self.max_iterations * 0.3:
            return "tso"
        if iteration >= self.max_iterations * 0.7:
            return "hba"
        if fitness - previous_fitness > self.convergence_threshold:
            return "hba"
        return "tso"

    def optimize(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_validation: np.ndarray,
        y_validation: np.ndarray,
    ) -> Dict[str, Any]:
        self.logger.info(
            "Starting TSO-HBA optimization (pop=%d, max_iter=%d, metric=%s)",
            self.population_size,
            self.max_iterations,
            self.objective_metric,
        )
        self.rng = np.random.default_rng(self.random_state)
        self.no_improvement_count = 0
        self.convergence_history = []
        self.tso_convergence_history = []
        self.hba_convergence_history = []
        self.phase_history = []
        self._eval_cache = {}
        self.total_evaluations = 0
        self.cache_hits = 0

        population = self._initialize_population()
        fitness_scores = np.array(
            [self._evaluate_fitness(ind, X_train, y_train, X_validation, y_validation) for ind in population],
            dtype=float,
        )
        best_idx = int(np.argmax(fitness_scores))
        self.best_solution = population[best_idx].copy()
        best_fitness = float(fitness_scores[best_idx])
        self.best_fitness = best_fitness
        previous_iter_best = -np.inf
        self.logger.info("Initial best fitness: %.4f", best_fitness)

        for iteration in tqdm(range(self.max_iterations), desc="Optimization Progress"):
            phase = self._adaptive_switching(iteration, best_fitness, previous_iter_best)
            previous_iter_best = best_fitness
            self.phase_history.append(phase)

            if phase == "tso":
                candidates = self._tuna_swarm_phase(population, self.best_solution, iteration)
            else:
                candidates = self._honey_badger_phase(population, self.best_solution, iteration)

            candidate_fitness = np.array(
                [self._evaluate_fitness(ind, X_train, y_train, X_validation, y_validation) for ind in candidates],
                dtype=float,
            )

            # Greedy per-individual selection (preserves elitism and prevents drift).
            improved_mask = candidate_fitness > fitness_scores
            population[improved_mask] = candidates[improved_mask]
            fitness_scores[improved_mask] = candidate_fitness[improved_mask]

            current_best_idx = int(np.argmax(fitness_scores))
            current_best_fitness = float(fitness_scores[current_best_idx])
            if current_best_fitness > best_fitness + 1e-12:
                delta = current_best_fitness - best_fitness
                best_fitness = current_best_fitness
                self.best_fitness = best_fitness
                self.best_solution = population[current_best_idx].copy()
                self.no_improvement_count = 0 if delta > self.convergence_threshold else self.no_improvement_count + 1
                self.logger.info(
                    "Iteration %d: New best fitness: %.4f (+%.5f, Phase: %s)",
                    iteration + 1,
                    best_fitness,
                    delta,
                    phase.upper(),
                )
            else:
                self.no_improvement_count += 1

            self.convergence_history.append(best_fitness)
            if phase == "tso":
                self.tso_convergence_history.append(best_fitness)
                self.hba_convergence_history.append(None)
            else:
                self.hba_convergence_history.append(best_fitness)
                self.tso_convergence_history.append(None)

            if self.no_improvement_count >= self.early_stopping_rounds:
                self.logger.info("Early stopping at iteration %d", iteration + 1)
                break

        best_params = self._decode_solution(self.best_solution)
        self.logger.info(
            "Optimization completed. Best %s: %.4f | evals=%d (unique=%d, cache_hits=%d)",
            self.objective_metric,
            best_fitness,
            self.total_evaluations,
            len(self._eval_cache),
            self.cache_hits,
        )
        self.logger.info("Best parameters: %s", best_params)
        self.logger.info(
            "TSO phases used: %d | HBA phases used: %d",
            sum(1 for p in self.phase_history if p == "tso"),
            sum(1 for p in self.phase_history if p == "hba"),
        )
        return best_params

    def get_convergence_history(self) -> List[float]:
        return self.convergence_history

    def get_best_params(self) -> Dict[str, Any]:
        if self.best_solution is None:
            raise ValueError("Optimization not performed yet")
        return self._decode_solution(self.best_solution)

    def plot_convergence_curve(self, save_path: str = "results/tso_hba_convergence_curve.png") -> None:
        if not self.convergence_history:
            raise ValueError("No convergence history available. Run optimization first.")
        plt.figure(figsize=(10, 6))
        plt.plot(
            range(1, len(self.convergence_history) + 1),
            self.convergence_history,
            linewidth=2,
            color="steelblue",
            marker="o",
            markersize=4,
        )
        plt.xlabel("Iteration", fontsize=12)
        plt.ylabel(f"Best {self.objective_metric}", fontsize=12)
        plt.title("TSO-HBA Optimization Convergence Curve", fontsize=14, fontweight="bold")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

    def plot_tso_convergence_curve(self, save_path: str = "results/tso_convergence_curve.png") -> None:
        if not self.tso_convergence_history:
            raise ValueError("No TSO convergence history available. Run optimization first.")
        tso_iterations = [i + 1 for i, val in enumerate(self.tso_convergence_history) if val is not None]
        tso_values = [val for val in self.tso_convergence_history if val is not None]
        plt.figure(figsize=(10, 6))
        plt.plot(tso_iterations, tso_values, linewidth=2, color="darkblue", marker="o", markersize=4, label="TSO Phase")
        plt.xlabel("Iteration", fontsize=12)
        plt.ylabel(f"Best {self.objective_metric}", fontsize=12)
        plt.title("TSO Phase Convergence Curve", fontsize=14, fontweight="bold")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

    def plot_hba_convergence_curve(self, save_path: str = "results/hba_convergence_curve.png") -> None:
        if not self.hba_convergence_history:
            raise ValueError("No HBA convergence history available. Run optimization first.")
        hba_iterations = [i + 1 for i, val in enumerate(self.hba_convergence_history) if val is not None]
        hba_values = [val for val in self.hba_convergence_history if val is not None]
        plt.figure(figsize=(10, 6))
        plt.plot(hba_iterations, hba_values, linewidth=2, color="darkorange", marker="s", markersize=4, label="HBA Phase")
        plt.xlabel("Iteration", fontsize=12)
        plt.ylabel(f"Best {self.objective_metric}", fontsize=12)
        plt.title("HBA Phase Convergence Curve", fontsize=14, fontweight="bold")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

    def plot_combined_convergence_curves(self, save_path: str = "results/combined_convergence_curve.png") -> None:
        if not self.convergence_history:
            raise ValueError("No convergence history available. Run optimization first.")
        tso_iterations = [i + 1 for i, val in enumerate(self.tso_convergence_history) if val is not None]
        tso_values = [val for val in self.tso_convergence_history if val is not None]
        hba_iterations = [i + 1 for i, val in enumerate(self.hba_convergence_history) if val is not None]
        hba_values = [val for val in self.hba_convergence_history if val is not None]
        plt.figure(figsize=(12, 6))
        if tso_iterations:
            plt.plot(tso_iterations, tso_values, linewidth=2, color="darkblue", marker="o", markersize=4, label="TSO Phase")
        if hba_iterations:
            plt.plot(hba_iterations, hba_values, linewidth=2, color="darkorange", marker="s", markersize=4, label="HBA Phase")
        plt.xlabel("Iteration", fontsize=12)
        plt.ylabel(f"Best {self.objective_metric}", fontsize=12)
        plt.title("TSO-HBA Combined Convergence Curves", fontsize=14, fontweight="bold")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
