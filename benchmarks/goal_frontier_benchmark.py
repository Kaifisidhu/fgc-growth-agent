"""Run the procedural delayed-goal benchmark for CGF and fixed baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fgc_growth.goal_frontier import run_benchmark_seed, summarize


def evaluate(seeds: int = 12, episodes: int = 900) -> dict:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--episodes", type=int, default=900)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--per-seed", type=Path)
    parser.add_argument("--min-adaptive-gain", type=float, default=-0.01)
    args = parser.parse_args()
    payload, frame, seed_frame, _ = evaluate(args.seeds, args.episodes)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    if args.records:
        args.records.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.records, index=False)
    if args.per_seed:
        args.per_seed.parent.mkdir(parents=True, exist_ok=True)
        seed_frame.to_csv(args.per_seed, index=False)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if payload["adaptive_vs_best_fixed_mean_gain"] < args.min_adaptive_gain:
        raise SystemExit("adaptive frontier failed minimum paired-gain gate")


if __name__ == "__main__":
    main()
