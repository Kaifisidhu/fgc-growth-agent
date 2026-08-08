"""Uncertainty-aware contextual world model for goal-capacity routing.

The model is deliberately small and auditable: a bootstrap ensemble of regularized
logistic models over a fixed nonlinear feature map.  The ensemble separates:

* predictive mean: which decision expert is likely to fit the current regime;
* epistemic spread: how much the fitted models disagree;
* conservative routing: under high risk and high uncertainty, preserve robust goals.

This is not a foundation model.  It is a transparent component that the autonomous
code laboratory can render, test, compare, and roll back.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import math

import numpy as np


CONTEXT_KEYS = ("risk", "goal_entropy", "model_entropy", "nuisance")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


@dataclass(frozen=True)
class PolynomialContextMap:
    """Auditable feature map with no learned code or arbitrary expressions."""

    include_cubic_risk: bool = True

    @property
    def names(self) -> tuple[str, ...]:
        names = ["bias", *CONTEXT_KEYS]
        names.extend(f"{key}^2" for key in CONTEXT_KEYS)
        for i, left in enumerate(CONTEXT_KEYS):
            for right in CONTEXT_KEYS[i + 1 :]:
                names.append(f"{left}*{right}")
        if self.include_cubic_risk:
            names.append("risk^3")
        return tuple(names)

    def transform_one(self, context: dict[str, float]) -> np.ndarray:
        values = np.asarray([float(context[key]) for key in CONTEXT_KEYS], dtype=float)
        values = np.clip(values, 0.0, 1.0)
        features: list[float] = [1.0, *values.tolist()]
        features.extend((values * values).tolist())
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                features.append(float(values[i] * values[j]))
        if self.include_cubic_risk:
            features.append(float(values[0] ** 3))
        return np.asarray(features, dtype=float)

    def transform(self, contexts: Iterable[dict[str, float]]) -> np.ndarray:
        rows = [self.transform_one(context) for context in contexts]
        if not rows:
            return np.empty((0, len(self.names)), dtype=float)
        return np.vstack(rows)


@dataclass(frozen=True)
class RouterDiagnostics:
    probability: float
    epistemic_std: float
    conservative_probability: float
    abstained: bool

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "probability": self.probability,
            "epistemic_std": self.epistemic_std,
            "conservative_probability": self.conservative_probability,
            "abstained": self.abstained,
        }


@dataclass
class BootstrapRouterEnsemble:
    """Bootstrap logistic ensemble with explicit uncertainty and calibration."""

    feature_map: PolynomialContextMap
    weights: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    robustness_bias: float = 1.35
    abstention_std: float = 0.16

    @classmethod
    def fit(
        cls,
        contexts: list[dict[str, float]],
        labels: np.ndarray,
        *,
        seed: int = 20260711,
        members: int = 13,
        epochs: int = 650,
        learning_rate: float = 0.08,
        l2: float = 0.025,
    ) -> "BootstrapRouterEnsemble":
        if members < 3:
            raise ValueError("at least three ensemble members are required")
        labels = np.asarray(labels, dtype=float)
        if labels.ndim != 1 or len(labels) != len(contexts):
            raise ValueError("labels must align with contexts")
        feature_map = PolynomialContextMap()
        raw = feature_map.transform(contexts)
        mean = raw[:, 1:].mean(axis=0)
        scale = raw[:, 1:].std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        x = raw.copy()
        x[:, 1:] = (x[:, 1:] - mean) / scale

        rng = np.random.default_rng(seed)
        fitted: list[np.ndarray] = []
        n = len(labels)
        for member in range(members):
            idx = rng.integers(0, n, size=n)
            xb = x[idx]
            yb = labels[idx]
            w = rng.normal(0.0, 0.06, size=x.shape[1])
            # Slightly different learning rates improve ensemble diversity.
            member_lr = learning_rate * (0.88 + 0.24 * rng.random())
            for epoch in range(epochs):
                pred = _sigmoid(xb @ w)
                grad = (xb.T @ (pred - yb)) / n
                reg = l2 * w
                reg[0] = 0.0
                schedule = member_lr / math.sqrt(1.0 + epoch / 180.0)
                w -= schedule * (grad + reg)
            fitted.append(w)
        return cls(feature_map, np.vstack(fitted), mean, scale)

    def _matrix(self, contexts: list[dict[str, float]]) -> np.ndarray:
        raw = self.feature_map.transform(contexts)
        x = raw.copy()
        if len(x):
            x[:, 1:] = (x[:, 1:] - self.feature_mean) / self.feature_scale
        return x

    def member_probabilities(self, contexts: list[dict[str, float]]) -> np.ndarray:
        x = self._matrix(contexts)
        if not len(x):
            return np.empty((len(self.weights), 0), dtype=float)
        return _sigmoid(self.weights @ x.T)

    def predict(self, contexts: list[dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
        probs = self.member_probabilities(contexts)
        return probs.mean(axis=0), probs.std(axis=0)

    def diagnose(self, context: dict[str, float]) -> RouterDiagnostics:
        mean, std = self.predict([context])
        p = float(mean[0])
        uncertainty = float(std[0])
        risk = float(np.clip(context["risk"], 0.0, 1.0))
        # Uncertainty is not treated as evidence for a particular regime.  It is
        # used only to bias decisions toward preserving robust goal capacity.
        conservative = float(np.clip(p + self.robustness_bias * uncertainty * (0.30 + 0.70 * risk), 0.0, 1.0))
        return RouterDiagnostics(
            probability=p,
            epistemic_std=uncertainty,
            conservative_probability=conservative,
            abstained=uncertainty >= self.abstention_std,
        )

    def route(self, context: dict[str, float]) -> float:
        return self.diagnose(context).conservative_probability

    def brier_score(self, contexts: list[dict[str, float]], labels: np.ndarray) -> float:
        mean, _ = self.predict(contexts)
        y = np.asarray(labels, dtype=float)
        return float(np.mean((mean - y) ** 2))

    def expected_calibration_error(
        self,
        contexts: list[dict[str, float]],
        labels: np.ndarray,
        bins: int = 10,
    ) -> float:
        probs, _ = self.predict(contexts)
        y = np.asarray(labels, dtype=float)
        total = len(y)
        error = 0.0
        edges = np.linspace(0.0, 1.0, bins + 1)
        for low, high in zip(edges[:-1], edges[1:]):
            mask = (probs >= low) & (probs < high if high < 1.0 else probs <= high)
            count = int(mask.sum())
            if count:
                confidence = float(probs[mask].mean())
                accuracy = float(y[mask].mean())
                error += count / total * abs(confidence - accuracy)
        return float(error)

    def to_dict(self) -> dict:
        return {
            "feature_names": list(self.feature_map.names),
            "weights": self.weights.tolist(),
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "robustness_bias": self.robustness_bias,
            "abstention_std": self.abstention_std,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "BootstrapRouterEnsemble":
        feature_map = PolynomialContextMap()
        if list(feature_map.names) != list(payload["feature_names"]):
            raise ValueError("feature-map schema mismatch")
        return cls(
            feature_map=feature_map,
            weights=np.asarray(payload["weights"], dtype=float),
            feature_mean=np.asarray(payload["feature_mean"], dtype=float),
            feature_scale=np.asarray(payload["feature_scale"], dtype=float),
            robustness_bias=float(payload.get("robustness_bias", 1.35)),
            abstention_std=float(payload.get("abstention_std", 0.16)),
        )
