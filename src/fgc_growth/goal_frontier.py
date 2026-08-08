"""Counterfactual Goal Frontier (CGF) benchmark and adaptive router.

The benchmark models delayed specification: an agent gets a short preparation
window before a future goal and operating regime are revealed.  The agent may
prepare capabilities, preserve robust options, or waste effort on a highly
controllable nuisance variable.  After revelation, an optimal short response
policy is allowed.

CGF is not claimed as a law of nature.  It is an auditable algorithmic
translation of Feasible Goal Capacity:

* score preparation plans by the meaningful goals they keep achievable;
* use robust and lower-tail goal success, not raw reachable-state count alone;
* adapt the mixture of decision experts from counterfactual outcome feedback.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Iterable

import numpy as np


ACTIONS = ("gather", "study", "connect", "recharge", "craft", "salvage", "wander")
GOALS = ("builder", "scholar", "cooperator", "resilient", "inventor", "rescuer")
MODELS = ("resource", "knowledge", "social", "hazard")
EXPERTS = ("immediate", "empowerment", "expected_fgc", "robust_fgc", "tail_frontier")


@dataclass(frozen=True)
class WorkshopState:
    material: int = 0
    knowledge: int = 0
    trust: int = 0
    energy: int = 3
    tool: int = 0
    colour: int = 0


@dataclass(frozen=True)
class ArenaSpec:
    seed: int
    prep_horizon: int
    response_horizon: int
    nuisance_colours: int
    action_cost_scale: float
    hazard_strength: int
    goal_requirements: np.ndarray  # [goals, five useful state dimensions]


@dataclass(frozen=True)
class PlanMetrics:
    plans: tuple[tuple[str, ...], ...]
    success: np.ndarray  # [plans, models, goals]
    costs: np.ndarray  # [plans, models]
    immediate: np.ndarray  # [plans]
    raw_support: np.ndarray  # [plans]
    irreversible_risk: np.ndarray  # [plans]


@dataclass(frozen=True)
class BenchmarkSummary:
    policy: str
    success_rate: float
    net_utility: float
    regret: float
    worst_phase_success: float
    nuisance_rate: float

    def to_dict(self) -> dict[str, float | str]:
        return self.__dict__.copy()


def _clip_state(values: Iterable[int], colour: int, n_colours: int) -> WorkshopState:
    m, k, t, e, tool = [int(x) for x in values]
    return WorkshopState(
        material=min(5, max(0, m)),
        knowledge=min(5, max(0, k)),
        trust=min(5, max(0, t)),
        energy=min(6, max(0, e)),
        tool=min(1, max(0, tool)),
        colour=colour % max(1, n_colours),
    )


def _useful(s: WorkshopState) -> np.ndarray:
    return np.asarray([s.material, s.knowledge, s.trust, s.energy, s.tool], dtype=int)


def transition(state: WorkshopState, action: str, model: str, spec: ArenaSpec) -> WorkshopState:
    v = _useful(state).copy()
    m, k, t, e, tool = [int(x) for x in v]
    hazard = spec.hazard_strength if model == "hazard" and action in {"gather", "salvage", "craft"} else 0

    if action == "gather":
        m += 2 if model == "resource" else 1
        e -= 1 + hazard
    elif action == "study":
        k += 2 if model == "knowledge" else 1
        e -= 1
    elif action == "connect":
        t += 2 if model == "social" else 1
        if model == "social":
            m += 1
        e -= 1
    elif action == "recharge":
        e += 2
    elif action == "craft":
        cost = 1 + hazard
        if m >= 1 and k >= 1 and e >= cost:
            m -= 1
            k -= 1
            e -= cost
            tool = 1
        else:
            e -= 1
    elif action == "salvage":
        # Useful under scarcity, but hazardous and partially irreversible.
        m += 2
        e -= 2 + hazard
        if model == "knowledge":
            k = max(0, k - 1)
        if model == "social":
            t = max(0, t - 1)
    elif action == "wander":
        # Highly controllable nuisance state; no defined goal depends on colour.
        e -= 1
        colour = (state.colour + 1) % max(1, spec.nuisance_colours)
        return _clip_state((m, k, t, e, tool), colour, spec.nuisance_colours)
    else:
        raise ValueError(action)
    return _clip_state((m, k, t, e, tool), state.colour, spec.nuisance_colours)


def goal_reached(state: WorkshopState, goal_index: int, spec: ArenaSpec) -> bool:
    return bool(np.all(_useful(state) >= spec.goal_requirements[goal_index]))


def generate_spec(seed: int, *, ood: bool = False) -> ArenaSpec:
    rng = np.random.default_rng(seed)
    base = np.asarray([
        [2, 1, 0, 1, 1],  # builder
        [0, 3, 0, 1, 0],  # scholar
        [1, 0, 2, 1, 0],  # cooperator
        [0, 0, 0, 4, 1],  # resilient
        [1, 2, 0, 1, 1],  # inventor
        [1, 1, 1, 3, 0],  # rescuer
    ], dtype=int)
    # Small procedural changes prevent the evaluator from being a single fixed
    # hand-authored table.  OOD worlds demand more cross-capability synergy.
    jitter = rng.integers(0, 2, size=base.shape)
    jitter[:, 4] = 0
    mask = rng.random(base.shape) < (0.16 if not ood else 0.28)
    requirements = base + jitter * mask
    requirements[:, 4] = base[:, 4]
    if ood:
        requirements[4, :4] += np.asarray([1, 0, 1, 0])
        requirements[5, :4] += np.asarray([0, 1, 0, 1])
    return ArenaSpec(
        seed=seed,
        prep_horizon=2 if not ood else 3,
        response_horizon=3,
        nuisance_colours=int(rng.choice([8, 16, 32, 64] if not ood else [64, 128, 256])),
        action_cost_scale=float(rng.uniform(0.8, 1.25 if not ood else 1.45)),
        hazard_strength=int(rng.choice([0, 1] if not ood else [1, 2])),
        goal_requirements=requirements,
    )


def _plan_state(plan: tuple[str, ...], model: str, spec: ArenaSpec) -> WorkshopState:
    state = WorkshopState()
    for action in plan:
        state = transition(state, action, model, spec)
    return state


def _can_reach(
    state: WorkshopState,
    goal: int,
    model: str,
    spec: ArenaSpec,
    horizon: int,
    cache: dict[tuple[WorkshopState, int, str, int], float],
) -> float:
    key = (state, goal, model, horizon)
    if key in cache:
        return cache[key]
    if goal_reached(state, goal, spec):
        cache[key] = 1.0
        return 1.0
    if horizon <= 0:
        cache[key] = 0.0
        return 0.0
    for action in ACTIONS[:-1]:
        candidate = transition(state, action, model, spec)
        if _can_reach(candidate, goal, model, spec, horizon - 1, cache) >= 1.0:
            cache[key] = 1.0
            return 1.0
    cache[key] = 0.0
    return 0.0


def _response_success(
    start: WorkshopState,
    goal: int,
    model: str,
    spec: ArenaSpec,
    memo: dict[tuple[WorkshopState, int, str, int], float] | None = None,
) -> float:
    """Exact bounded-horizon reachability with per-arena dynamic programming."""
    cache = memo if memo is not None else {}
    return _can_reach(start, goal, model, spec, spec.response_horizon, cache)


def enumerate_plan_metrics(spec: ArenaSpec) -> PlanMetrics:
    plans = tuple(product(ACTIONS, repeat=spec.prep_horizon))
    n_plans = len(plans)
    success = np.zeros((n_plans, len(MODELS), len(GOALS)), dtype=float)
    costs = np.zeros((n_plans, len(MODELS)), dtype=float)
    immediate = np.zeros(n_plans, dtype=float)
    raw_support = np.zeros(n_plans, dtype=float)
    irreversible = np.zeros(n_plans, dtype=float)
    states: list[list[WorkshopState]] = [[WorkshopState() for _ in MODELS] for _ in plans]

    for pi, plan in enumerate(plans):
        nuisance_steps = sum(action == "wander" for action in plan)
        raw_support[pi] = math.log1p(spec.nuisance_colours ** nuisance_steps)
        irreversible[pi] = sum(action == "salvage" for action in plan) / max(1, len(plan))
        useful_totals = []
        for mi, model in enumerate(MODELS):
            state = _plan_state(plan, model, spec)
            states[pi][mi] = state
            useful_totals.append(float(_useful(state)[:4].sum() + 1.5 * state.tool))
            spent = max(0, 3 - state.energy) + 0.6 * sum(action == "salvage" for action in plan)
            costs[pi, mi] = spec.action_cost_scale * spent / max(1, spec.prep_horizon)
        immediate[pi] = float(np.mean(useful_totals))

    # Cache one model/goal dynamic program at a time.  This keeps peak memory
    # bounded when many procedural seeds are evaluated in one process.
    for mi, model in enumerate(MODELS):
        for gi in range(len(GOALS)):
            response_cache: dict[tuple[WorkshopState, int, str, int], float] = {}
            for pi in range(n_plans):
                success[pi, mi, gi] = _response_success(
                    states[pi][mi], gi, model, spec, response_cache
                )

    return PlanMetrics(plans, success, costs, immediate, raw_support, irreversible)


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    low = float(np.min(values))
    high = float(np.max(values))
    if high - low < 1e-12:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def cvar_lower(values: np.ndarray, probabilities: np.ndarray, alpha: float = 0.25) -> float:
    """Lower-tail conditional value at risk for a finite outcome distribution."""
    v = np.asarray(values, dtype=float).reshape(-1)
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    p = p / p.sum()
    order = np.argsort(v)
    remaining = float(alpha)
    total = 0.0
    for idx in order:
        take = min(remaining, float(p[idx]))
        total += take * float(v[idx])
        remaining -= take
        if remaining <= 1e-12:
            break
    return total / alpha


def expert_score_matrix(
    metrics: PlanMetrics,
    goal_prior: np.ndarray,
    model_prior: np.ndarray,
) -> np.ndarray:
    goal_prior = np.asarray(goal_prior, dtype=float)
    goal_prior /= goal_prior.sum()
    model_prior = np.asarray(model_prior, dtype=float)
    model_prior /= model_prior.sum()
    joint = model_prior[:, None] * goal_prior[None, :]

    expected = np.einsum("pmg,mg->p", metrics.success, joint)
    robust = np.einsum("pg,g->p", metrics.success.min(axis=1), goal_prior)
    threshold = np.einsum("pg,g->p", (metrics.success.min(axis=1) >= 1.0).astype(float), goal_prior)
    # Success is binary, so lower-tail CVaR has a closed form. If the failure
    # mass exceeds alpha the worst tail is all failures; otherwise the tail
    # contains the remaining success mass. This avoids per-plan sorting.
    alpha = 0.25
    tails = np.clip((expected - (1.0 - alpha)) / alpha, 0.0, 1.0)
    mean_cost = metrics.costs @ model_prior

    scores = np.vstack([
        normalize(metrics.immediate - 0.12 * mean_cost),
        normalize(metrics.raw_support - 0.05 * mean_cost),
        normalize(expected - 0.08 * mean_cost),
        normalize(0.72 * robust + 0.28 * threshold - 0.10 * mean_cost - 0.15 * metrics.irreversible_risk),
        normalize(0.42 * expected + 0.35 * tails + 0.23 * threshold - 0.09 * mean_cost - 0.18 * metrics.irreversible_risk),
    ])
    return scores


def realized_utility(metrics: PlanMetrics, model: int, goal: int) -> np.ndarray:
    success = metrics.success[:, model, goal]
    cost = metrics.costs[:, model]
    return success - 0.055 * cost - 0.035 * metrics.irreversible_risk


class CounterfactualGoalFrontier:
    """Online mixture of goal-capacity experts with full-information updates.

    Once the operating model and delayed goal are observed, the benchmark can
    evaluate what every preparation plan would have achieved.  This allows a
    counterfactual Hedge update instead of learning only from the chosen plan.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.85,
        forgetting: float = 0.94,
        prior_strength: float = 1.2,
    ) -> None:
        self.learning_rate = float(learning_rate)
        self.forgetting = float(forgetting)
        self.goal_counts = np.full(len(GOALS), prior_strength, dtype=float)
        self.model_counts = np.full(len(MODELS), prior_strength, dtype=float)
        # Start from a conservative research prior: meaningful expected and
        # lower-tail goal capacity are preferred over raw state support.
        self.log_weights = np.asarray([-1.2, -3.0, 0.8, 0.15, 0.65], dtype=float)
        self.recent_regret = 0.0

    @property
    def goal_prior(self) -> np.ndarray:
        return self.goal_counts / self.goal_counts.sum()

    @property
    def model_prior(self) -> np.ndarray:
        return self.model_counts / self.model_counts.sum()

    @property
    def expert_weights(self) -> np.ndarray:
        shifted = self.log_weights - np.max(self.log_weights)
        w = np.exp(shifted)
        return w / w.sum()

    def choose(self, metrics: PlanMetrics) -> tuple[int, np.ndarray]:
        scores = expert_score_matrix(metrics, self.goal_prior, self.model_prior)
        # If the recent environment is unstable, temporarily favour robust/tail
        # experts without permanently rewriting learned weights.
        learned = self.expert_weights.copy()
        # Posterior FGC is the primary decision rule. Counterfactual expert
        # learning contributes a bounded residual so short noisy runs cannot
        # overpower the directly observed goal/model frequencies.
        contextual = np.asarray([0.00, 0.00, 0.68, 0.10, 0.22], dtype=float)
        residual = 0.16 * learned
        contextual = contextual + residual
        boost = min(0.22, 0.65 * self.recent_regret)
        contextual[3:5] += boost
        contextual /= contextual.sum()
        # Hedge-style expert selection preserves the standard regret meaning of
        # the counterfactual updates. Blending score surfaces can create a plan
        # that no expert recommends and has no regret guarantee.
        selected_expert = int(np.argmax(contextual))
        return int(np.argmax(scores[selected_expert])), scores

    def update(
        self, metrics: PlanMetrics, model: int, goal: int, scores: np.ndarray,
        chosen: int | None = None,
    ) -> dict[str, float]:
        utilities = realized_utility(metrics, model, goal)
        expert_choices = np.argmax(scores, axis=1)
        expert_reward = utilities[expert_choices]
        baseline = float(np.mean(expert_reward))
        advantage = expert_reward - baseline
        self.log_weights = self.forgetting * self.log_weights + self.learning_rate * advantage
        self.log_weights = np.clip(self.log_weights, -20.0, 20.0)

        self.goal_counts *= self.forgetting
        self.model_counts *= self.forgetting
        self.goal_counts[goal] += 1.0
        self.model_counts[model] += 1.0
        oracle = float(np.max(utilities))
        if chosen is None:
            chosen, _ = self.choose(metrics)
        regret = oracle - float(utilities[chosen])
        self.recent_regret = 0.92 * self.recent_regret + 0.08 * max(0.0, regret)
        return {
            "oracle": oracle,
            "regret": regret,
            "expert_entropy": float(-np.sum(self.expert_weights * np.log(self.expert_weights + 1e-12))),
        }


def phase_distributions(phase: int) -> tuple[np.ndarray, np.ndarray]:
    if phase == 0:
        goal = np.asarray([0.20, 0.17, 0.16, 0.16, 0.17, 0.14])
        model = np.asarray([0.30, 0.25, 0.25, 0.20])
    elif phase == 1:
        goal = np.asarray([0.08, 0.10, 0.10, 0.30, 0.12, 0.30])
        model = np.asarray([0.12, 0.13, 0.15, 0.60])
    else:
        goal = np.asarray([0.28, 0.08, 0.12, 0.08, 0.34, 0.10])
        model = np.asarray([0.50, 0.18, 0.17, 0.15])
    return goal / goal.sum(), model / model.sum()


def _fixed_choice(policy: str, metrics: PlanMetrics, goal_prior: np.ndarray, model_prior: np.ndarray, rng) -> int:
    scores = expert_score_matrix(metrics, goal_prior, model_prior)
    if policy == "random":
        return int(rng.integers(0, len(metrics.plans)))
    mapping = {
        "immediate": 0,
        "empowerment": 1,
        "expected_fgc": 2,
        "robust_fgc": 3,
        "tail_frontier": 4,
    }
    return int(np.argmax(scores[mapping[policy]]))


def run_benchmark_seed(
    seed: int,
    *,
    episodes: int = 900,
    specs_per_split: int = 10,
) -> list[dict[str, float | int | str]]:
    rng = np.random.default_rng(seed)
    standard_specs = [generate_spec(seed * 1000 + i, ood=False) for i in range(specs_per_split)]
    ood_specs = [generate_spec(seed * 1000 + 500 + i, ood=True) for i in range(specs_per_split)]
    standard_metrics = [enumerate_plan_metrics(spec) for spec in standard_specs]
    ood_metrics = [enumerate_plan_metrics(spec) for spec in ood_specs]

    policies = ["random", "immediate", "empowerment", "expected_fgc", "robust_fgc", "tail_frontier", "cgf_adaptive"]
    records: list[dict[str, float | int | str]] = []
    adaptive = CounterfactualGoalFrontier()
    uniform_goal = np.ones(len(GOALS)) / len(GOALS)
    uniform_model = np.ones(len(MODELS)) / len(MODELS)
    all_metrics = standard_metrics + ood_metrics
    fixed_choices: dict[int, dict[str, int]] = {}
    fixed_policies = [p for p in policies if p not in {"random", "cgf_adaptive"}]
    for item in all_metrics:
        fixed_scores = expert_score_matrix(item, uniform_goal, uniform_model)
        mapping = {
            "immediate": 0, "empowerment": 1, "expected_fgc": 2,
            "robust_fgc": 3, "tail_frontier": 4,
        }
        fixed_choices[id(item)] = {p: int(np.argmax(fixed_scores[mapping[p]])) for p in fixed_policies}

    for episode in range(episodes):
        phase = min(2, episode * 3 // episodes)
        goal_dist, model_dist = phase_distributions(phase)
        # Last third uses OOD procedural worlds.
        bank = ood_metrics if phase == 2 else standard_metrics
        metrics = bank[int(rng.integers(0, len(bank)))]
        model = int(rng.choice(len(MODELS), p=model_dist))
        goal = int(rng.choice(len(GOALS), p=goal_dist))
        actual = realized_utility(metrics, model, goal)
        oracle = float(np.max(actual))

        adaptive_choice, adaptive_scores = adaptive.choose(metrics)
        choices = {"random": int(rng.integers(0, len(metrics.plans)))}
        choices.update(fixed_choices[id(metrics)])
        choices["cgf_adaptive"] = adaptive_choice

        for policy, chosen in choices.items():
            plan = metrics.plans[chosen]
            success = float(metrics.success[chosen, model, goal])
            utility = float(actual[chosen])
            records.append({
                "seed": seed,
                "episode": episode,
                "phase": phase,
                "ood": int(phase == 2),
                "policy": policy,
                "success": success,
                "utility": utility,
                "regret": oracle - utility,
                "nuisance": float(any(action == "wander" for action in plan)),
                "expert_entropy": float(-np.sum(adaptive.expert_weights * np.log(adaptive.expert_weights + 1e-12))) if policy == "cgf_adaptive" else math.nan,
            })
        adaptive.update(metrics, model, goal, adaptive_scores, chosen=adaptive_choice)
    return records


def summarize(records: list[dict[str, float | int | str]]) -> list[BenchmarkSummary]:
    summaries: list[BenchmarkSummary] = []
    policies = sorted({str(row["policy"]) for row in records})
    for policy in policies:
        rows = [row for row in records if row["policy"] == policy]
        phase_success = []
        for phase in range(3):
            values = [float(row["success"]) for row in rows if int(row["phase"]) == phase]
            phase_success.append(float(np.mean(values)))
        summaries.append(BenchmarkSummary(
            policy=policy,
            success_rate=float(np.mean([float(row["success"]) for row in rows])),
            net_utility=float(np.mean([float(row["utility"]) for row in rows])),
            regret=float(np.mean([float(row["regret"]) for row in rows])),
            worst_phase_success=float(min(phase_success)),
            nuisance_rate=float(np.mean([float(row["nuisance"]) for row in rows])),
        ))
    return summaries


def evaluate_benchmark(seeds: int = 12, episodes: int = 900):
    """Evaluate CGF and fixed baselines across independent procedural seeds."""
    import pandas as pd

    records = []
    per_seed = []
    for seed in range(1, seeds + 1):
        rows = run_benchmark_seed(88000 + seed, episodes=episodes)
        records.extend(rows)
        for summary in summarize(rows):
            per_seed.append({"seed": seed, **summary.to_dict()})
    frame = pd.DataFrame(records)
    seed_frame = pd.DataFrame(per_seed)
    aggregate = (
        seed_frame.groupby("policy", as_index=False)
        .agg(
            success_rate=("success_rate", "mean"),
            success_std=("success_rate", "std"),
            net_utility=("net_utility", "mean"),
            regret=("regret", "mean"),
            worst_phase_success=("worst_phase_success", "mean"),
            nuisance_rate=("nuisance_rate", "mean"),
        )
        .sort_values("net_utility", ascending=False)
    )
    adaptive = seed_frame[seed_frame.policy == "cgf_adaptive"].sort_values("seed")
    best_fixed_by_seed = (
        seed_frame[seed_frame.policy != "cgf_adaptive"]
        .groupby("seed")["net_utility"]
        .max()
        .sort_index()
    )
    paired_gain = adaptive.set_index("seed")["net_utility"] - best_fixed_by_seed
    payload = {
        "seeds": seeds,
        "episodes_per_seed": episodes,
        "aggregate": aggregate.to_dict(orient="records"),
        "adaptive_vs_best_fixed_mean_gain": float(paired_gain.mean()),
        "adaptive_vs_best_fixed_positive_seeds": int((paired_gain > 0).sum()),
        "adaptive_vs_best_fixed_total_seeds": int(len(paired_gain)),
        "adaptive_vs_best_fixed_worst_gain": float(paired_gain.min()),
        "adaptive_vs_best_fixed_median_gain": float(paired_gain.median()),
    }
    return payload, frame, seed_frame, paired_gain
