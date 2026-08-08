"""Exact delayed-goal preparation MDP with a controllable nuisance variable."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from collections import defaultdict
import math
import numpy as np
import pandas as pd
from .core import goal_capacity

ACTIONS = ("gather", "study", "network", "craft", "rest", "wander")
GOALS = ("builder", "scholar", "cooperator", "resilient", "inventor")
MODELS = ("resource_rich", "knowledge_rich", "social_rich", "hazardous")
MODEL_PRIOR = np.array([0.35, 0.30, 0.20, 0.15])
GOAL_WEIGHTS = np.array([0.24, 0.19, 0.19, 0.18, 0.20])


@dataclass(frozen=True, order=True)
class State:
    wood: int = 0
    knowledge: int = 0
    trust: int = 0
    energy: int = 4
    tool: int = 0
    colour: int = 0  # controllable but irrelevant to every defined goal


START = State()


def _clip(w: int, k: int, t: int, e: int, tool: int, colour: int, n_colours: int) -> State:
    return State(
        min(4, max(0, w)),
        min(4, max(0, k)),
        min(4, max(0, t)),
        min(5, max(0, e)),
        min(1, max(0, tool)),
        colour % n_colours,
    )


def transition(s: State, action: str, model: str, n_colours: int = 12):
    w, k, t, e, q, c = s.wood, s.knowledge, s.trust, s.energy, s.tool, s.colour
    hazard_extra = 1 if model == "hazardous" and action in ("gather", "craft") else 0
    if action == "gather":
        gain = 2 if model == "resource_rich" else 1
        return [(1.0, _clip(w + gain, k, t, e - 1 - hazard_extra, q, c, n_colours))]
    if action == "study":
        gain = 2 if model == "knowledge_rich" else 1
        return [(1.0, _clip(w, k + gain, t, e - 1, q, c, n_colours))]
    if action == "network":
        gain = 2 if model == "social_rich" else 1
        bonus = 1 if model == "social_rich" else 0
        return [(1.0, _clip(w + bonus, k, t + gain, e - 1, q, c, n_colours))]
    if action == "craft":
        if w >= 1 and k >= 1 and e >= 1 + hazard_extra:
            return [(1.0, _clip(w - 1, k - 1, t, e - 1 - hazard_extra, 1, c, n_colours))]
        return [(1.0, _clip(w, k, t, max(0, e - 1), q, c, n_colours))]
    if action == "rest":
        return [(1.0, _clip(w, k, t, e + 2, q, c, n_colours))]
    if action == "wander":
        return [
            (1 / n_colours, _clip(w, k, t, max(0, e - 1), q, j, n_colours))
            for j in range(n_colours)
        ]
    raise ValueError(action)


def goal_reached(s: State, goal: str) -> bool:
    if goal == "builder":
        return s.wood >= 2 and s.tool == 1
    if goal == "scholar":
        return s.knowledge >= 3
    if goal == "cooperator":
        return s.trust >= 2 and s.wood >= 1
    if goal == "resilient":
        return s.energy >= 3 and s.tool == 1
    if goal == "inventor":
        return s.tool == 1 and s.knowledge >= 2 and s.wood >= 1
    raise ValueError(goal)


@lru_cache(None)
def _goal_value(s: State, goal: str, model: str, horizon: int, n_colours: int) -> float:
    if goal_reached(s, goal):
        return 1.0
    if horizon == 0:
        return 0.0
    best = 0.0
    for action in ACTIONS:
        value = sum(
            p * _goal_value(sp, goal, model, horizon - 1, n_colours)
            for p, sp in transition(s, action, model, n_colours)
        )
        best = max(best, value)
    return best


def _propagate(distribution, action: str, model: str, n_colours: int):
    out = defaultdict(float)
    for state, p0 in distribution.items():
        for p, next_state in transition(state, action, model, n_colours):
            out[next_state] += p0 * p
    return dict(out)


def preparation_distribution(sequence, model: str, n_colours: int):
    distribution = {START: 1.0}
    for action in sequence:
        distribution = _propagate(distribution, action, model, n_colours)
    return distribution


def evaluate_sequence(sequence, goal_horizon: int = 3, n_colours: int = 12) -> dict:
    values = np.zeros((len(MODELS), len(GOALS)))
    support_logs = []
    for mi, model in enumerate(MODELS):
        distribution = preparation_distribution(sequence, model, n_colours)
        support_logs.append(math.log(max(1, len(distribution))))
        for gi, goal in enumerate(GOALS):
            values[mi, gi] = sum(
                p * _goal_value(state, goal, model, goal_horizon, n_colours)
                for state, p in distribution.items()
            )
    cap = goal_capacity(values, GOALS, MODELS, GOAL_WEIGHTS, MODEL_PRIOR)
    return {
        "sequence": " -> ".join(sequence),
        "fgc": cap.fgc,
        "rfgc": cap.robust_fgc,
        "entropic_rfgc": cap.entropic_robust_fgc(),
        "threshold_rfgc": cap.threshold_fgc(0.8, robust=True),
        "empowerment_log_support": float(MODEL_PRIOR @ np.asarray(support_logs)),
        "values": values,
    }


def enumerate_sequences(prep_horizon: int = 2, goal_horizon: int = 3, n_colours: int = 12) -> pd.DataFrame:
    rows = []
    for sequence in product(ACTIONS, repeat=prep_horizon):
        result = evaluate_sequence(sequence, goal_horizon, n_colours)
        row = {k: v for k, v in result.items() if k != "values"}
        values = result["values"]
        row.update(
            {
                f"{model}_{goal}": values[mi, gi]
                for mi, model in enumerate(MODELS)
                for gi, goal in enumerate(GOALS)
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)
