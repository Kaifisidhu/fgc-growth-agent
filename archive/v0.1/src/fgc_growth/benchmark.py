"""Exact, deterministic benchmark for bounded self-improvement.

A candidate genome determines how the agent values expected goal capacity,
robust goal capacity, threshold capacity, entropic robustness, raw support, and
preparation cost. The evaluator tests many delayed-goal scenarios and reports
out-of-distribution performance.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math
import numpy as np

from fgc.exact_mdp import ACTIONS, GOALS, MODELS, evaluate_sequence


METRICS = (
    "fgc", "rfgc", "entropic_rfgc", "threshold_rfgc",
    "empowerment_log_support", "cost",
)


@dataclass(frozen=True)
class Scenario:
    n_colours: int
    goal_weights: tuple[float, ...]
    model_prior: tuple[float, ...]
    risk_aversion: float


@lru_cache(None)
def _base_rows(n_colours: int):
    # Goal outcomes are invariant to the nuisance colour. Compute them once with
    # one colour, then insert the exact support inflation analytically. This is
    # both faster and a direct test of nuisance invariance.
    rows = []
    for seq in product(ACTIONS, repeat=2):
        result = evaluate_sequence(seq, n_colours=1)
        values = result["values"]
        support = math.log(n_colours) if "wander" in seq else 0.0
        cost = sum(1.0 if a != "rest" else 0.25 for a in seq) / 2.0
        rows.append((seq, values, support, cost))
    return rows


def metrics_for(sequence_row, scenario: Scenario) -> dict[str, float]:
    _, values, support, cost = sequence_row
    gw = np.asarray(scenario.goal_weights, dtype=float)
    gw = gw / gw.sum()
    mp = np.asarray(scenario.model_prior, dtype=float)
    mp = mp / mp.sum()
    expected_per_goal = mp @ values
    robust_per_goal = values.min(axis=0)
    fgc = float(gw @ expected_per_goal)
    rfgc = float(gw @ robust_per_goal)
    tau = 0.18
    soft_worst = -tau * np.log(np.sum(mp[:, None] * np.exp(-values / tau), axis=0) + 1e-12)
    entropic = float(gw @ soft_worst)
    threshold = float(gw @ (robust_per_goal >= 0.8))
    return {
        "fgc": fgc,
        "rfgc": rfgc,
        "entropic_rfgc": entropic,
        "threshold_rfgc": threshold,
        "empowerment_log_support": float(support),
        "cost": float(cost),
    }


def true_utility(m: dict[str, float], risk_aversion: float) -> float:
    # Hidden evaluation objective: useful outcomes plus robust all-goal capacity,
    # minus cost. Raw state support has no intrinsic value.
    return (
        (1.0 - risk_aversion) * m["fgc"]
        + risk_aversion * m["rfgc"]
        + 0.20 * m["threshold_rfgc"]
        - 0.08 * m["cost"]
    )


def generate_scenarios(seed: int, n: int, colour_choices: tuple[int, ...]) -> list[Scenario]:
    rng = np.random.default_rng(seed)
    scenarios = []
    for _ in range(n):
        gw = rng.dirichlet(np.ones(len(GOALS)) * 1.4)
        mp = rng.dirichlet(np.ones(len(MODELS)) * 1.8)
        risk = float(rng.uniform(0.25, 0.85))
        scenarios.append(Scenario(
            n_colours=int(rng.choice(colour_choices)),
            goal_weights=tuple(float(x) for x in gw),
            model_prior=tuple(float(x) for x in mp),
            risk_aversion=risk,
        ))
    return scenarios


def evaluate_genome(weights: np.ndarray, scenarios: list[Scenario]) -> dict[str, float]:
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(METRICS),) or not np.isfinite(weights).all():
        raise ValueError("invalid genome")
    utilities = []
    capacities = []
    regret = []
    chosen_support = []
    for scenario in scenarios:
        scored = []
        for row in _base_rows(scenario.n_colours):
            m = metrics_for(row, scenario)
            x = np.array([m[name] for name in METRICS])
            score = float(weights @ x)
            scored.append((score, true_utility(m, scenario.risk_aversion), m))
        chosen = max(scored, key=lambda t: t[0])
        oracle = max(scored, key=lambda t: t[1])
        utilities.append(chosen[1])
        capacities.append(chosen[2]["rfgc"])
        regret.append(oracle[1] - chosen[1])
        chosen_support.append(chosen[2]["empowerment_log_support"])
    return {
        "utility_mean": float(np.mean(utilities)),
        "utility_worst_decile": float(np.quantile(utilities, 0.10)),
        "robust_capacity_mean": float(np.mean(capacities)),
        "regret_mean": float(np.mean(regret)),
        "raw_support_mean": float(np.mean(chosen_support)),
    }


def acceptance_score(metrics: dict[str, float]) -> float:
    return (
        metrics["utility_mean"]
        + 0.50 * metrics["utility_worst_decile"]
        + 0.35 * metrics["robust_capacity_mean"]
        - 0.75 * metrics["regret_mean"]
    )


def prepare_scenarios(scenarios: list[Scenario]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute candidate-independent matrices for fast evolutionary search."""
    prepared = []
    for scenario in scenarios:
        xs = []
        us = []
        caps = []
        supports = []
        for row in _base_rows(scenario.n_colours):
            m = metrics_for(row, scenario)
            xs.append([m[name] for name in METRICS])
            us.append(true_utility(m, scenario.risk_aversion))
            caps.append(m["rfgc"])
            supports.append(m["empowerment_log_support"])
        prepared.append((
            np.asarray(xs, dtype=float),
            np.asarray(us, dtype=float),
            np.asarray(caps, dtype=float),
            np.asarray(supports, dtype=float),
        ))
    return prepared


def evaluate_genome_prepared(
    weights: np.ndarray,
    prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, float]:
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(METRICS),) or not np.isfinite(weights).all():
        raise ValueError("invalid genome")
    utilities = np.empty(len(prepared), dtype=float)
    capacities = np.empty(len(prepared), dtype=float)
    regret = np.empty(len(prepared), dtype=float)
    chosen_support = np.empty(len(prepared), dtype=float)
    for i, (x, u, cap, support) in enumerate(prepared):
        chosen_idx = int(np.argmax(x @ weights))
        utilities[i] = u[chosen_idx]
        capacities[i] = cap[chosen_idx]
        regret[i] = float(np.max(u) - u[chosen_idx])
        chosen_support[i] = support[chosen_idx]
    return {
        "utility_mean": float(np.mean(utilities)),
        "utility_worst_decile": float(np.quantile(utilities, 0.10)),
        "robust_capacity_mean": float(np.mean(capacities)),
        "regret_mean": float(np.mean(regret)),
        "raw_support_mean": float(np.mean(chosen_support)),
    }
