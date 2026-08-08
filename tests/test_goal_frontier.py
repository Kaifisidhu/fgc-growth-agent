import numpy as np

from fgc_growth.goal_frontier import (
    CounterfactualGoalFrontier,
    enumerate_plan_metrics,
    expert_score_matrix,
    generate_spec,
    run_benchmark_seed,
    summarize,
)


def test_goal_frontier_metrics_are_bounded():
    metrics = enumerate_plan_metrics(generate_spec(41))
    assert metrics.success.ndim == 3
    assert np.all((metrics.success >= 0.0) & (metrics.success <= 1.0))
    scores = expert_score_matrix(metrics, np.ones(6), np.ones(4))
    assert scores.shape == (5, len(metrics.plans))
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_adaptive_agent_updates_without_nan():
    metrics = enumerate_plan_metrics(generate_spec(42))
    agent = CounterfactualGoalFrontier()
    chosen, scores = agent.choose(metrics)
    assert 0 <= chosen < len(metrics.plans)
    agent.update(metrics, model=3, goal=5, scores=scores)
    assert np.isfinite(agent.expert_weights).all()
    assert np.isclose(agent.expert_weights.sum(), 1.0)


def test_short_benchmark_runs_all_policies():
    rows = run_benchmark_seed(77, episodes=30, specs_per_split=2)
    summaries = summarize(rows)
    assert len(summaries) == 7
    assert all(0.0 <= item.success_rate <= 1.0 for item in summaries)
