"""Core definitions for Feasible Goal Capacity (FGC).

FGC measures expected success on a distribution of future goals after a
preparation phase. Robust FGC takes the worst case over a model ambiguity set.
The implementation is intentionally small and dependency-light.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Hashable, Iterable, Mapping, Sequence
import math
import numpy as np

State = Hashable
Goal = Hashable
Model = Hashable


@dataclass(frozen=True)
class GoalCapacityResult:
    goal_names: tuple[Goal, ...]
    model_names: tuple[Model, ...]
    values: np.ndarray  # shape [models, goals]
    model_prior: np.ndarray
    goal_weights: np.ndarray

    @property
    def expected_per_goal(self) -> np.ndarray:
        return self.model_prior @ self.values

    @property
    def robust_per_goal(self) -> np.ndarray:
        return self.values.min(axis=0)

    @property
    def fgc(self) -> float:
        return float(self.goal_weights @ self.expected_per_goal)

    @property
    def robust_fgc(self) -> float:
        return float(self.goal_weights @ self.robust_per_goal)

    def entropic_robust_fgc(self, temperature: float = 0.18) -> float:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        soft_worst = -temperature * np.log(
            np.sum(
                self.model_prior[:, None]
                * np.exp(-self.values / temperature),
                axis=0,
            )
            + 1e-12
        )
        return float(self.goal_weights @ soft_worst)

    def threshold_fgc(self, threshold: float = 0.8, robust: bool = True) -> float:
        per_goal = self.robust_per_goal if robust else self.expected_per_goal
        return float(self.goal_weights @ (per_goal >= threshold))


def normalize_weights(weights: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(weights, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(f"{name} must be a nonempty vector")
    if np.any(arr < 0) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite and nonnegative")
    total = arr.sum()
    if total <= 0:
        raise ValueError(f"{name} must have positive sum")
    return arr / total


def goal_capacity(
    values: np.ndarray,
    goal_names: Sequence[Goal],
    model_names: Sequence[Model],
    goal_weights: Sequence[float] | None = None,
    model_prior: Sequence[float] | None = None,
) -> GoalCapacityResult:
    """Create a validated FGC result from P(goal success | state, model).

    Args:
        values: Matrix with shape [number of models, number of goals].
        goal_names: Labels for the future goals.
        model_names: Labels for transition models or environments.
        goal_weights: Probability/importance weights over goals.
        model_prior: Probability weights over models.
    """
    v = np.asarray(values, dtype=float)
    if v.shape != (len(model_names), len(goal_names)):
        raise ValueError("values shape must be [models, goals]")
    if not np.isfinite(v).all() or np.any((v < -1e-10) | (v > 1 + 1e-10)):
        raise ValueError("success values must lie in [0, 1]")
    v = np.clip(v, 0.0, 1.0)
    gw = normalize_weights(
        np.ones(len(goal_names)) if goal_weights is None else goal_weights,
        "goal_weights",
    )
    mp = normalize_weights(
        np.ones(len(model_names)) if model_prior is None else model_prior,
        "model_prior",
    )
    return GoalCapacityResult(
        tuple(goal_names), tuple(model_names), v, mp, gw
    )


def creation_gain(before: GoalCapacityResult, after: GoalCapacityResult) -> float:
    """Change in robust feasible-goal capacity after an action."""
    if before.goal_names != after.goal_names or before.model_names != after.model_names:
        raise ValueError("before and after must refer to the same goals and models")
    return after.robust_fgc - before.robust_fgc


def option_conversion_efficiency(
    goal_progress: float,
    capacity_gain: float,
    work: float,
    risk: float = 0.0,
    beta: float = 1.0,
    risk_penalty: float = 1.0,
    eps: float = 1e-9,
) -> float:
    """Creation value per unit work, with risk and option preservation."""
    numerator = goal_progress + beta * max(0.0, capacity_gain) - risk_penalty * risk
    return float(numerator / (max(0.0, work) + eps))
