"""Counterfactual mirror updates for adaptive objective weights."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class CounterfactualMirrorWeights:
    """Online multiplicative-weights controller.

    Each objective predicts the value of each candidate action. After an action
    and outcome are observed, each objective receives counterfactual credit
    relative to the mixture policy's expected prediction. Uncertain objectives
    can be penalized to avoid chasing noisy estimates.
    """

    n_objectives: int
    learning_rate: float = 0.15
    uncertainty_penalty: float = 0.05
    min_weight: float = 1e-4

    def __post_init__(self) -> None:
        if self.n_objectives < 1:
            raise ValueError("n_objectives must be positive")
        self.log_weights = np.zeros(self.n_objectives, dtype=float)

    @property
    def weights(self) -> np.ndarray:
        z = self.log_weights - np.max(self.log_weights)
        w = np.exp(z)
        w = np.maximum(w, self.min_weight)
        return w / w.sum()

    def action_distribution(
        self,
        objective_action_values: np.ndarray,
        temperature: float = 0.2,
    ) -> np.ndarray:
        q = np.asarray(objective_action_values, dtype=float)
        if q.ndim != 2 or q.shape[0] != self.n_objectives:
            raise ValueError("values must have shape [objectives, actions]")
        mixture = self.weights @ q
        logits = (mixture - mixture.max()) / max(temperature, 1e-8)
        probs = np.exp(logits)
        return probs / probs.sum()

    def update(
        self,
        chosen_action: int,
        objective_action_values: np.ndarray,
        realized_objective_returns: np.ndarray,
        objective_uncertainty: np.ndarray | None = None,
    ) -> np.ndarray:
        q = np.asarray(objective_action_values, dtype=float)
        y = np.asarray(realized_objective_returns, dtype=float)
        if q.ndim != 2 or q.shape[0] != self.n_objectives:
            raise ValueError("values must have shape [objectives, actions]")
        if y.shape != (self.n_objectives,):
            raise ValueError("realized returns must match objective count")
        if not 0 <= chosen_action < q.shape[1]:
            raise IndexError("chosen_action out of range")
        uncertainty = (
            np.zeros(self.n_objectives)
            if objective_uncertainty is None
            else np.asarray(objective_uncertainty, dtype=float)
        )
        # Credit = realized return minus each expert's average predicted return.
        baseline = q.mean(axis=1)
        counterfactual_credit = y - baseline
        self.log_weights += self.learning_rate * (
            counterfactual_credit - self.uncertainty_penalty * uncertainty
        )
        self.log_weights -= np.max(self.log_weights)
        return self.weights.copy()
