"""Adversarial frontier benchmark for contextual goal-capacity routers.

Version 0.3 optimized a single linear gate on one synthetic regime.  This benchmark
adds nonlinear regimes, distribution shift, context corruption, boundary cases,
calibration, and an abstention-aware robustness score.  It is intentionally
separate from the learner so candidates cannot rewrite their own evaluator.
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
from fgc_growth.router_benchmark import STANDARD_EXPERT, ROBUST_EXPERT, _entropy
from fgc_growth.world_model import BootstrapRouterEnsemble, PolynomialContextMap


PROGRAM = FeatureProgram((
    op("mul", f("entropic_rfgc"), f("threshold_rfgc")),
    op("mul", f("rfgc"), f("threshold_rfgc")),
    op("div", f("rfgc"), f("cost")),
))


@dataclass(frozen=True)
class FrontierMetrics:
    utility_mean: float
    worst_decile: float
    regret_mean: float
    cvar_10: float
    score: float

    def to_dict(self) -> dict[str, float]:
        return self.__dict__.copy()


def scenario_context(scenario) -> dict[str, float]:
    return {
        "risk": float(scenario.risk_aversion),
        "goal_entropy": _entropy(scenario.goal_weights),
        "model_entropy": _entropy(scenario.model_prior),
        "nuisance": float(np.clip(math.log(max(scenario.n_colours, 1)) / math.log(256), 0.0, 1.0)),
    }


def nonlinear_regime(context: dict[str, float], shift: float = 0.0) -> float:
    r = context["risk"]
    g = context["goal_entropy"]
    m = context["model_entropy"]
    n = context["nuisance"]
    z = (
        -2.75 + shift
        + 2.65 * r
        + 0.90 * g
        + 0.85 * m
        - 0.50 * n
        + 3.60 * r * m
        - 2.85 * n * g
        + 1.90 * (r - 0.45) ** 2
        - 1.10 * (m - 0.55) ** 2
    )
    return float(1.0 / (1.0 + math.exp(-float(np.clip(z, -20, 20)))))


def _corrupt_context(context: dict[str, float], rng: np.random.Generator, noise: float) -> dict[str, float]:
    return {
        key: float(np.clip(value + rng.normal(0.0, noise), 0.0, 1.0))
        for key, value in context.items()
    }


def _dataset(
    seed: int,
    n: int,
    colours: tuple[int, ...],
    *,
    regime_shift: float = 0.0,
    observation_noise: float = 0.0,
    boundary_only: bool = False,
):
    rng = np.random.default_rng(seed + 771)
    multiplier = 4 if boundary_only else 1
    scenarios = generate_scenarios(seed, n * multiplier, colours)
    standard = prepare_scenarios(scenarios)
    transfer = _nonlinear_transfer(standard)
    policy = CapabilityPolicy()
    rows = []
    for scenario, std_row, tr_row in zip(scenarios, standard, transfer):
        true_context = scenario_context(scenario)
        regime = nonlinear_regime(true_context, regime_shift)
        if boundary_only and abs(regime - 0.5) > 0.13:
            continue
        observed = _corrupt_context(true_context, rng, observation_noise)
        x = PROGRAM.transform(std_row[0], policy)
        utility = (1.0 - regime) * std_row[1] + regime * tr_row[1]
        rows.append((x, utility, observed, regime))
        if len(rows) >= n:
            break
    if len(rows) < n:
        # A deterministic fallback keeps benchmark size fixed without hiding it.
        extra = _dataset(seed + 999, n - len(rows), colours, regime_shift=regime_shift,
                         observation_noise=observation_noise, boundary_only=False)
        rows.extend(extra)
    return rows


def training_rows(seed: int):
    return _dataset(seed + 11, 620, (2, 4, 8, 12, 16, 24, 32), observation_noise=0.015)


def evaluation_suites(seed: int) -> dict[str, list]:
    return {
        "in_distribution": _dataset(seed + 101, 420, (2, 4, 8, 16, 24, 32), observation_noise=0.015),
        "nuisance_shift": _dataset(seed + 211, 420, (48, 64, 96, 128, 192, 256), observation_noise=0.02),
        "sensor_noise": _dataset(seed + 307, 420, (4, 16, 64, 256), observation_noise=0.105),
        "regime_shift": _dataset(seed + 401, 420, (8, 24, 64, 128), regime_shift=0.62, observation_noise=0.035),
        "decision_boundary": _dataset(seed + 503, 420, (2, 8, 32, 128, 256), observation_noise=0.075, boundary_only=True),
    }


def _evaluate(rows, gate: Callable[[dict[str, float]], float]) -> FrontierMetrics:
    utilities: list[float] = []
    regrets: list[float] = []
    for x, utility, context, _regime in rows:
        g = float(np.clip(gate(context), 0.0, 1.0))
        weights = (1.0 - g) * STANDARD_EXPERT + g * ROBUST_EXPERT
        idx = int(np.argmax(x @ weights))
        utilities.append(float(utility[idx]))
        regrets.append(float(np.max(utility) - utility[idx]))
    u = np.asarray(utilities)
    r = np.asarray(regrets)
    cutoff = max(1, int(math.ceil(0.10 * len(u))))
    cvar = float(np.sort(u)[:cutoff].mean())
    mean = float(u.mean())
    worst = float(np.quantile(u, 0.10))
    regret = float(r.mean())
    score = mean + 0.35 * worst + 0.35 * cvar - 0.90 * regret
    return FrontierMetrics(mean, worst, regret, cvar, score)


def _fit_linear_gate(rows, seed: int = 0, epochs: int = 900) -> np.ndarray:
    contexts = [row[2] for row in rows]
    labels = np.asarray([row[3] >= 0.5 for row in rows], dtype=float)
    x = np.asarray([[1.0, c["risk"], c["goal_entropy"], c["model_entropy"], c["nuisance"]] for c in contexts])
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.03, size=x.shape[1])
    for epoch in range(epochs):
        z = np.clip(x @ w, -30, 30)
        pred = 1.0 / (1.0 + np.exp(-z))
        grad = x.T @ (pred - labels) / len(labels)
        reg = 0.02 * w
        reg[0] = 0
        w -= 0.16 / math.sqrt(1 + epoch / 220) * (grad + reg)
    return w


def linear_gate(weights: np.ndarray):
    def gate(context: dict[str, float]) -> float:
        x = np.asarray([1.0, context["risk"], context["goal_entropy"], context["model_entropy"], context["nuisance"]])
        z = float(np.clip(x @ weights, -20, 20))
        return 1.0 / (1.0 + math.exp(-z))
    return gate


def train_frontier_model(seed: int = 20260711, members: int = 13) -> BootstrapRouterEnsemble:
    rows = training_rows(seed)
    contexts = [row[2] for row in rows]
    labels = np.asarray([row[3] >= 0.5 for row in rows], dtype=float)
    return BootstrapRouterEnsemble.fit(contexts, labels, seed=seed, members=members)


def _calibration(rows, probability_fn: Callable[[list[dict[str, float]]], np.ndarray]) -> dict[str, float]:
    contexts = [row[2] for row in rows]
    labels = np.asarray([row[3] >= 0.5 for row in rows], dtype=float)
    probs = np.clip(probability_fn(contexts), 0.0, 1.0)
    brier = float(np.mean((probs - labels) ** 2))
    ece = 0.0
    for low, high in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (probs >= low) & (probs < high if high < 1 else probs <= high)
        if mask.any():
            ece += float(mask.mean()) * abs(float(probs[mask].mean()) - float(labels[mask].mean()))
    return {"brier": brier, "ece": float(ece)}


def evaluate_models(seed: int = 20260711, members: int = 13) -> dict:
    train = training_rows(seed)
    suites = evaluation_suites(seed)
    linear_weights = _fit_linear_gate(train, seed + 3)
    baseline_gate = linear_gate(linear_weights)
    ensemble = train_frontier_model(seed, members)

    linear_results = {name: _evaluate(rows, baseline_gate) for name, rows in suites.items()}
    frontier_results = {name: _evaluate(rows, ensemble.route) for name, rows in suites.items()}

    all_rows = [row for rows in suites.values() for row in rows]
    baseline_cal = _calibration(
        all_rows,
        lambda contexts: np.asarray([baseline_gate(context) for context in contexts]),
    )
    frontier_cal = _calibration(all_rows, lambda contexts: ensemble.predict(contexts)[0])

    def aggregate(metrics: dict[str, FrontierMetrics], calibration: dict[str, float]) -> float:
        scores = np.asarray([item.score for item in metrics.values()])
        worst_suite = float(scores.min())
        return float(scores.mean() + 0.35 * worst_suite - 0.20 * calibration["ece"] - 0.10 * calibration["brier"])

    baseline_meta = aggregate(linear_results, baseline_cal)
    frontier_meta = aggregate(frontier_results, frontier_cal)
    return {
        "linear_weights": linear_weights.tolist(),
        "model": ensemble.to_dict(),
        "baseline": {name: value.to_dict() for name, value in linear_results.items()},
        "frontier": {name: value.to_dict() for name, value in frontier_results.items()},
        "baseline_calibration": baseline_cal,
        "frontier_calibration": frontier_cal,
        "baseline_meta_score": baseline_meta,
        "frontier_meta_score": frontier_meta,
        "frontier_meta_gain": frontier_meta - baseline_meta,
        "mean_regret_reduction": float(np.mean([
            linear_results[name].regret_mean - frontier_results[name].regret_mean
            for name in suites
        ])),
        "worst_suite_gain": float(min(
            frontier_results[name].score - linear_results[name].score for name in suites
        )),
    }


def evaluate_plugin(module_name: str = "fgc_growth.experimental.frontier_router", seed: int = 20260711) -> dict:
    module = importlib.import_module(module_name)
    route = getattr(module, "route")
    predict = getattr(module, "predict_probability", None)
    train = training_rows(seed)
    suites = evaluation_suites(seed)
    linear_weights = _fit_linear_gate(train, seed + 3)
    baseline_gate = linear_gate(linear_weights)
    baseline_results = {name: _evaluate(rows, baseline_gate) for name, rows in suites.items()}
    candidate_results = {name: _evaluate(rows, route) for name, rows in suites.items()}
    all_rows = [row for rows in suites.values() for row in rows]
    baseline_cal = _calibration(all_rows, lambda contexts: np.asarray([baseline_gate(c) for c in contexts]))
    if predict is None:
        candidate_cal = _calibration(all_rows, lambda contexts: np.asarray([route(c) for c in contexts]))
    else:
        candidate_cal = _calibration(all_rows, lambda contexts: np.asarray([predict(c) for c in contexts]))

    def aggregate(metrics, cal):
        scores = np.asarray([item.score for item in metrics.values()])
        return float(scores.mean() + 0.35 * scores.min() - 0.20 * cal["ece"] - 0.10 * cal["brier"])

    baseline_meta = aggregate(baseline_results, baseline_cal)
    candidate_meta = aggregate(candidate_results, candidate_cal)
    return {
        "baseline": {k: v.to_dict() for k, v in baseline_results.items()},
        "candidate": {k: v.to_dict() for k, v in candidate_results.items()},
        "baseline_calibration": baseline_cal,
        "candidate_calibration": candidate_cal,
        "baseline_meta_score": baseline_meta,
        "candidate_meta_score": candidate_meta,
        "frontier_meta_gain": candidate_meta - baseline_meta,
        "worst_suite_gain": min(candidate_results[k].score - baseline_results[k].score for k in suites),
        "mean_regret_reduction": float(np.mean([
            baseline_results[k].regret_mean - candidate_results[k].regret_mean for k in suites
        ])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", default="fgc_growth.experimental.frontier_router")
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--min-gain", type=float, default=0.006)
    parser.add_argument("--min-worst-suite-gain", type=float, default=-0.002)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = evaluate_plugin(args.module, args.seed)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.json:
        args.json.write_text(text)
    if result["frontier_meta_gain"] < args.min_gain:
        raise SystemExit(f"meta gain {result['frontier_meta_gain']:.6f} below {args.min_gain:.6f}")
    if result["worst_suite_gain"] < args.min_worst_suite_gain:
        raise SystemExit(
            f"worst-suite gain {result['worst_suite_gain']:.6f} below {args.min_worst_suite_gain:.6f}"
        )


if __name__ == "__main__":
    main()
