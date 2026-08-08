"""Contextual mathematical-router benchmark.

The v0.2 feature learner exposed a real trade-off: one nonlinear feature helped
transfer tasks while slightly hurting the original linear benchmark. This task
asks candidate code to infer which expert should dominate from observable
context, instead of forcing one formula on every environment.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from fgc_growth.benchmark import generate_scenarios, prepare_scenarios
from fgc_growth.feature_dsl import FeatureProgram, f, op
from fgc_growth.feature_evolution import _nonlinear_transfer
from fgc_growth.policy import CapabilityPolicy


PROGRAM = FeatureProgram((
    op("mul", f("entropic_rfgc"), f("threshold_rfgc")),
    op("mul", f("rfgc"), f("threshold_rfgc")),
    op("div", f("rfgc"), f("cost")),
))
STANDARD_EXPERT = np.array([
    2.5869299932, 1.1591629365, 2.4994687576, 1.9753185623,
    -0.8468908572, -1.3105225805, 3.0233039415, 0.6685713994,
    -2.2088266387,
], dtype=float)
ROBUST_EXPERT = np.array([
    1.9011029101, 2.0575714756, 1.2218191627, 0.0236016523,
    -1.2576731046, -0.6103373178, 0.0310239495, 1.5250450683,
    2.2205199175,
], dtype=float)


@dataclass(frozen=True)
class RouterMetrics:
    utility_mean: float
    worst_decile: float
    regret_mean: float
    score: float

    def to_dict(self) -> dict[str, float]:
        return self.__dict__.copy()


def _entropy(values: tuple[float, ...]) -> float:
    x = np.asarray(values, dtype=float)
    x = x / x.sum()
    return float(-np.sum(x * np.log(x + 1e-12)) / max(math.log(len(x)), 1e-12))


def scenario_context(scenario) -> dict[str, float]:
    return {
        "risk": float(scenario.risk_aversion),
        "goal_entropy": _entropy(scenario.goal_weights),
        "model_entropy": _entropy(scenario.model_prior),
        "nuisance": float(np.clip(math.log(max(scenario.n_colours, 1)) / math.log(256), 0.0, 1.0)),
    }


def hidden_regime(context: dict[str, float]) -> float:
    """Unobserved task mixture used only by the evaluator."""
    z = (
        -3.15
        + 3.10 * context["risk"]
        + 1.25 * context["model_entropy"]
        + 0.75 * context["goal_entropy"]
        - 0.55 * context["nuisance"]
    )
    return float(1.0 / (1.0 + math.exp(-z)))


def _dataset(seed: int, n: int, colours: tuple[int, ...]):
    scenarios = generate_scenarios(seed, n, colours)
    standard = prepare_scenarios(scenarios)
    transfer = _nonlinear_transfer(standard)
    policy = CapabilityPolicy()
    rows = []
    for scenario, std_row, tr_row in zip(scenarios, standard, transfer):
        x = PROGRAM.transform(std_row[0], policy)
        context = scenario_context(scenario)
        regime = 1.0 if hidden_regime(context) >= 0.5 else 0.0
        utility = (1.0 - regime) * std_row[1] + regime * tr_row[1]
        rows.append((x, utility, context))
    return rows


def _evaluate(rows, gate: Callable[[dict[str, float]], float]) -> RouterMetrics:
    utilities = []
    regrets = []
    for x, utility, context in rows:
        g = float(np.clip(gate(context), 0.0, 1.0))
        weights = (1.0 - g) * STANDARD_EXPERT + g * ROBUST_EXPERT
        idx = int(np.argmax(x @ weights))
        utilities.append(float(utility[idx]))
        regrets.append(float(np.max(utility) - utility[idx]))
    mean = float(np.mean(utilities))
    worst = float(np.quantile(utilities, 0.10))
    regret = float(np.mean(regrets))
    score = mean + 0.45 * worst - 0.80 * regret
    return RouterMetrics(mean, worst, regret, score)


def constant_baseline(rows) -> tuple[float, RouterMetrics]:
    candidates = []
    for g in np.linspace(0.0, 1.0, 101):
        metrics = _evaluate(rows, lambda _c, value=float(g): value)
        candidates.append((metrics.score, float(g), metrics))
    _, gate, metrics = max(candidates, key=lambda item: item[0])
    return gate, metrics


def gate_from_coefficients(coefficients: np.ndarray):
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.shape != (5,):
        raise ValueError("router requires five coefficients")

    def gate(context: dict[str, float]) -> float:
        x = np.array([
            1.0, context["risk"], context["goal_entropy"],
            context["model_entropy"], context["nuisance"],
        ])
        z = float(np.clip(coefficients @ x, -20.0, 20.0))
        return 1.0 / (1.0 + math.exp(-z))
    return gate


def optimize_coefficients(seed: int = 20260711, iterations: int = 1800) -> tuple[np.ndarray, RouterMetrics]:
    rows = _dataset(seed + 101, 360, (2, 4, 8, 12, 24, 32))
    rng = np.random.default_rng(seed)
    best = np.zeros(5)
    best_metrics = _evaluate(rows, gate_from_coefficients(best))
    for i in range(iterations):
        scale = max(0.03, 1.15 * (0.997 ** i))
        candidate = np.clip(best + rng.normal(0.0, scale, size=5), -10.0, 10.0)
        metrics = _evaluate(rows, gate_from_coefficients(candidate))
        if metrics.score > best_metrics.score:
            best, best_metrics = candidate, metrics
    return best, best_metrics


def evaluate_plugin(module_name: str = "fgc_growth.experimental.contextual_router") -> dict:
    module = importlib.import_module(module_name)
    gate = getattr(module, "route")
    train = _dataset(20260901, 420, (2, 4, 8, 16, 32))
    holdout = _dataset(20260999, 520, (48, 64, 96, 128, 192, 256))
    constant_gate, train_baseline = constant_baseline(train)
    holdout_baseline = _evaluate(holdout, lambda _c: constant_gate)
    train_candidate = _evaluate(train, gate)
    holdout_candidate = _evaluate(holdout, gate)
    return {
        "constant_gate": constant_gate,
        "train_baseline": train_baseline.to_dict(),
        "holdout_baseline": holdout_baseline.to_dict(),
        "train_candidate": train_candidate.to_dict(),
        "holdout_candidate": holdout_candidate.to_dict(),
        "holdout_score_gain": holdout_candidate.score - holdout_baseline.score,
        "holdout_regret_reduction": holdout_baseline.regret_mean - holdout_candidate.regret_mean,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", default="fgc_growth.experimental.contextual_router")
    parser.add_argument("--min-gain", type=float, default=0.002)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = evaluate_plugin(args.module)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.json:
        args.json.write_text(text)
    if result["holdout_score_gain"] < args.min_gain:
        raise SystemExit(f"holdout gain {result['holdout_score_gain']:.6f} below {args.min_gain:.6f}")


if __name__ == "__main__":
    main()
