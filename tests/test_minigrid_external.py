import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("minigrid")

from fgc_growth.minigrid_agents import FGCSemanticAgent
from fgc_growth.minigrid_semantics import abstract_goal_capacity, mission_target, snapshot


def run(env_id: str, seed: int = 0):
    env = gym.make(env_id)
    env.reset(seed=seed)
    agent = FGCSemanticAgent()
    agent.reset()
    total = 0.0
    for _ in range(env.unwrapped.max_steps):
        _, reward, terminated, truncated, _ = env.step(agent.act(env))
        total += reward
        if terminated or truncated:
            break
    env.close()
    return total


def test_semantic_target_and_capacity():
    env = gym.make("MiniGrid-DoorKey-5x5-v0")
    env.reset(seed=0)
    s = snapshot(env)
    assert mission_target(s) is not None
    assert 0.0 <= abstract_goal_capacity(s) <= 1.0
    env.close()


def test_fgc_solves_empty():
    assert run("MiniGrid-Empty-5x5-v0", 0) > 0


def test_fgc_solves_doorkey():
    assert run("MiniGrid-DoorKey-5x5-v0", 1) > 0


def test_fgc_solves_unlock():
    assert run("MiniGrid-Unlock-v0", 2) > 0
