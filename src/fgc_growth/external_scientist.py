from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd

from .minigrid_agents import FGCWeights


def acceptance_score(summary: pd.DataFrame) -> float:
    row = summary.loc[summary["agent"] == "fgc_semantic"].iloc[0]
    return float(
        2.0 * row["success_rate"]
        + 0.5 * row["mean_reward"]
        - 0.15 * row["failure_rate"]
        - 0.10 * row["mean_capacity_drop"]
        - 0.001 * row["median_steps"]
    )


def mutate(weights: FGCWeights, rng: random.Random, scale: float = 0.35) -> FGCWeights:
    values = asdict(weights)
    for key in values:
        values[key] = max(0.0, float(values[key]) * np.exp(rng.gauss(0.0, scale)))
    return FGCWeights(**values)


def search(evaluate_fn, summarize_fn, envs: list[str], train_seeds: list[int], holdout_seeds: list[int], out: Path, candidates: int = 20, seed: int = 7):
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    incumbent = FGCWeights()
    train_df = evaluate_fn(envs, train_seeds, incumbent)
    incumbent_score = acceptance_score(summarize_fn(train_df))
    ledger = []

    for iteration in range(candidates):
        candidate = mutate(incumbent, rng)
        candidate_df = evaluate_fn(envs, train_seeds, candidate)
        candidate_score = acceptance_score(summarize_fn(candidate_df))
        accepted = candidate_score > incumbent_score + 1e-6
        ledger.append({
            "iteration": iteration,
            "candidate_score": candidate_score,
            "incumbent_score_before": incumbent_score,
            "accepted": accepted,
            **{f"w_{k}": v for k, v in asdict(candidate).items()},
        })
        if accepted:
            incumbent, incumbent_score = candidate, candidate_score

    holdout_df = evaluate_fn(envs, holdout_seeds, incumbent)
    holdout_summary = summarize_fn(holdout_df)
    pd.DataFrame(ledger).to_csv(out / "weight_search_ledger.csv", index=False)
    holdout_df.to_csv(out / "holdout_episodes.csv", index=False)
    holdout_summary.to_csv(out / "holdout_summary.csv", index=False)
    with open(out / "learned_weights.json", "w", encoding="utf-8") as f:
        json.dump({"weights": asdict(incumbent), "train_score": incumbent_score}, f, indent=2)
    return incumbent, holdout_summary
