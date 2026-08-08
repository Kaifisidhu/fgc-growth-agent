from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import pandas as pd

from fgc_growth.minigrid_agents import (
    DirectGoalAgent,
    EmpowermentAgent,
    FGCSemanticAgent,
    FGCWeights,
    RandomAgent,
    ReachabilityAgent,
)
from fgc_growth.minigrid_semantics import abstract_goal_capacity, snapshot

DEFAULT_ENVS = [
    "MiniGrid-Empty-Random-6x6-v0",
    "MiniGrid-DoorKey-6x6-v0",
    "MiniGrid-Unlock-v0",
    "MiniGrid-LavaCrossingS9N2-v0",
]

def make_agents(seed: int, weights: FGCWeights | None = None):
    return [
        RandomAgent(seed=seed),
        DirectGoalAgent(),
        ReachabilityAgent(),
        EmpowermentAgent(),
        FGCSemanticAgent(weights=weights or FGCWeights()),
    ]


def run_episode(env_id: str, agent, seed: int) -> dict:
    env = gym.make(env_id)
    _, _ = env.reset(seed=seed)
    agent.reset()
    start = time.perf_counter()
    initial_capacity = abstract_goal_capacity(snapshot(env))
    min_capacity = initial_capacity
    reward_sum = 0.0
    terminated = truncated = False
    steps = 0
    step_budget = min(int(env.unwrapped.max_steps), 120)
    for steps in range(1, step_budget + 1):
        action = agent.act(env)
        _, reward, terminated, truncated, _ = env.step(action)
        reward_sum += float(reward)
        min_capacity = min(min_capacity, abstract_goal_capacity(snapshot(env)))
        if terminated or truncated:
            break
    elapsed = time.perf_counter() - start
    success = bool(terminated and reward_sum > 0)
    failure = bool(terminated and reward_sum <= 0)
    env.close()
    return {
        "environment": env_id,
        "agent": agent.name,
        "seed": seed,
        "success": success,
        "failure": failure,
        "reward": reward_sum,
        "steps": steps,
        "initial_capacity": initial_capacity,
        "minimum_capacity": min_capacity,
        "capacity_drop": initial_capacity - min_capacity,
        "wall_seconds": elapsed,
    }


def evaluate(envs: list[str], seeds: list[int], weights: FGCWeights | None = None) -> pd.DataFrame:
    rows = []
    for env_id in envs:
        for seed in seeds:
            for agent in make_agents(seed, weights):
                rows.append(run_episode(env_id, agent, seed))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("agent", as_index=False)
        .agg(
            success_rate=("success", "mean"),
            mean_reward=("reward", "mean"),
            median_steps=("steps", "median"),
            failure_rate=("failure", "mean"),
            mean_capacity_drop=("capacity_drop", "mean"),
            mean_wall_seconds=("wall_seconds", "mean"),
        )
        .sort_values(["success_rate", "mean_reward"], ascending=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/minigrid_external"))
    parser.add_argument("--seeds", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(1000, 1000 + args.seeds))
    df = evaluate(DEFAULT_ENVS, seeds)
    summary = summarize(df)
    df.to_csv(args.out / "episodes.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    per_env = (
        df.groupby(["environment", "agent"], as_index=False)
        .agg(success_rate=("success", "mean"), mean_reward=("reward", "mean"), median_steps=("steps", "median"))
    )
    per_env.to_csv(args.out / "per_environment.csv", index=False)
    with open(args.out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"environments": DEFAULT_ENVS, "seeds": seeds, "fgc_weights": asdict(FGCWeights())}, f, indent=2)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
