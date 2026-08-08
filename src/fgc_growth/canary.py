"""Statistical gate for candidate-to-canary promotion."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CanaryDecision:
    accepted: bool
    mean_gain: float
    lower_95: float
    upper_95: float
    worst_decile_gain: float
    reasons: tuple[str, ...]


class CanaryGate:
    def __init__(self, minimum_lower_bound: float = 0.0, worst_decile_tolerance: float = -0.002) -> None:
        self.minimum_lower_bound = minimum_lower_bound
        self.worst_decile_tolerance = worst_decile_tolerance

    def evaluate(self, paired_gains: np.ndarray, seed: int = 20260711, bootstrap_samples: int = 4000) -> CanaryDecision:
        gains = np.asarray(paired_gains, dtype=float)
        if gains.ndim != 1 or len(gains) < 10:
            raise ValueError("at least ten paired benchmark gains are required")
        rng = np.random.default_rng(seed)
        samples = rng.choice(gains, size=(bootstrap_samples, len(gains)), replace=True).mean(axis=1)
        lower, upper = np.quantile(samples, [0.025, 0.975])
        worst = float(np.quantile(gains, 0.10))
        reasons: list[str] = []
        if lower <= self.minimum_lower_bound:
            reasons.append("bootstrap lower confidence bound is insufficient")
        if worst < self.worst_decile_tolerance:
            reasons.append("worst-decile regression exceeds tolerance")
        return CanaryDecision(
            accepted=not reasons,
            mean_gain=float(gains.mean()),
            lower_95=float(lower),
            upper_95=float(upper),
            worst_decile_gain=worst,
            reasons=tuple(reasons),
        )
