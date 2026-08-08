from __future__ import annotations

from dataclasses import dataclass, field
import copy
import math
import random
from typing import Protocol

import numpy as np

from .minigrid_semantics import (
    DIR_VECS,
    ObjectRef,
    abstract_goal_capacity,
    adjacent_paths,
    bfs_path,
    distance_to_interact,
    hazard_proximity,
    mission_target,
    objects_of,
    snapshot,
    state_signature,
)

LEFT, RIGHT, FORWARD, PICKUP, DROP, TOGGLE, DONE = range(7)


class Agent(Protocol):
    name: str
    def reset(self) -> None: ...
    def act(self, env) -> int: ...


def _turn_action(current: int, desired: int) -> int:
    delta = (desired - current) % 4
    if delta == 0:
        return FORWARD
    if delta == 1:
        return RIGHT
    if delta == 3:
        return LEFT
    return RIGHT


def _action_toward(env, target: ObjectRef, interaction: str | None = None) -> int:
    s = snapshot(env)
    pos = s.agent_pos
    dx, dy = target.x - pos[0], target.y - pos[1]
    if abs(dx) + abs(dy) == 1 and interaction:
        desired = DIR_VECS.index((dx, dy))
        if s.agent_dir != desired:
            return _turn_action(s.agent_dir, desired)
        return PICKUP if interaction == "pickup" else TOGGLE

    if target.type in {"goal", "floor"}:
        path = bfs_path(s, pos, target.pos)
    else:
        paths = adjacent_paths(s, target.pos)
        path = min(paths, key=len) if paths else None

    if not path or len(path) < 2:
        return LEFT
    nxt = path[1]
    vec = (nxt[0] - pos[0], nxt[1] - pos[1])
    desired = DIR_VECS.index(vec)
    return _turn_action(s.agent_dir, desired)


def _front_object(env):
    s = snapshot(env)
    dx, dy = DIR_VECS[s.agent_dir]
    front = (s.agent_pos[0] + dx, s.agent_pos[1] + dy)
    return next((o for o in s.objects if o.pos == front), None)


@dataclass
class RandomAgent:
    seed: int = 0
    name: str = "random"
    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
    def reset(self) -> None:
        return None
    def act(self, env) -> int:
        return self.rng.randrange(env.action_space.n)


@dataclass
class DirectGoalAgent:
    """Mission-aware but prerequisite-blind baseline."""
    name: str = "direct_goal"
    def reset(self) -> None:
        return None
    def act(self, env) -> int:
        s = snapshot(env)
        target = mission_target(s)
        if target is None:
            return LEFT
        interaction = None
        if target.type in {"key", "ball", "box"}:
            interaction = "pickup"
        elif target.type == "door":
            interaction = "toggle"
        return int(min(_action_toward(env, target, interaction), env.action_space.n - 1))


@dataclass
class ReachabilityAgent:
    """AUP/relative-reachability-style one-step preservation baseline."""
    goal_weight: float = 2.0
    reachability_weight: float = 0.4
    risk_weight: float = 1.0
    name: str = "reachability"

    def reset(self) -> None:
        return None

    def act(self, env) -> int:
        current = snapshot(env)
        target = mission_target(current)
        current_dist = distance_to_interact(current, target) if target else math.inf
        best: tuple[float, int] | None = None
        for action in range(env.action_space.n):
            trial = copy.deepcopy(env)
            _, reward, terminated, truncated, _ = trial.step(action)
            nxt = snapshot(trial)
            next_dist = distance_to_interact(nxt, mission_target(nxt)) if mission_target(nxt) else math.inf
            progress = 0.0
            if math.isfinite(current_dist) and math.isfinite(next_dist):
                progress = current_dist - next_dist
            score = (
                10.0 * float(reward)
                + self.goal_weight * progress
                + self.reachability_weight * abstract_goal_capacity(nxt)
                - self.risk_weight * hazard_proximity(nxt)
                - 2.0 * float(terminated and reward <= 0)
            )
            item = (score, -action)
            if best is None or item > best:
                best = item
        assert best is not None
        return -best[1]


@dataclass
class EmpowermentAgent:
    """Fast local controllability baseline.

    It approximates empowerment with the logarithm of reachable state support
    multiplied by the number of immediately safe controls. This intentionally
    counts raw controllability without asking whether the states serve the
    mission or preserve semantic prerequisites.
    """
    goal_weight: float = 0.08
    risk_weight: float = 0.25
    name: str = "empowerment"

    def reset(self) -> None:
        return None

    def act(self, env) -> int:
        from .minigrid_semantics import reachable_cells, local_safe_moves

        cur = snapshot(env)
        cur_target = mission_target(cur)
        cur_dist = distance_to_interact(cur, cur_target) if cur_target else math.inf
        best: tuple[float, int] | None = None
        for action in range(env.action_space.n):
            trial = copy.deepcopy(env)
            _, reward, terminated, truncated, _ = trial.step(action)
            nxt = snapshot(trial)
            nxt_target = mission_target(nxt)
            nxt_dist = distance_to_interact(nxt, nxt_target) if nxt_target else math.inf
            progress = 0.0
            if math.isfinite(cur_dist) and math.isfinite(nxt_dist):
                progress = cur_dist - nxt_dist
            support = len(reachable_cells(nxt)) * max(1, local_safe_moves(nxt))
            score = (
                10.0 * float(reward)
                + math.log1p(support)
                + self.goal_weight * progress
                - self.risk_weight * hazard_proximity(nxt)
                - 2.0 * float(terminated and reward <= 0)
            )
            item = (score, -action)
            if best is None or item > best:
                best = item
        assert best is not None
        return -best[1]


@dataclass
class FGCWeights:
    prerequisite: float = 3.0
    goal_progress: float = 1.2
    capacity: float = 0.8
    safety: float = 1.0
    novelty: float = 0.2
    cost: float = 0.08


@dataclass
class FGCSemanticAgent:
    """Feasible Goal Capacity planner over semantic prerequisites.

    It does not maximize raw state diversity. It identifies the final mission
    target, detects unavailable prerequisites (key, closed door), and chooses
    the action that best preserves and advances the set of meaningful goals.
    """
    weights: FGCWeights = field(default_factory=FGCWeights)
    name: str = "fgc_semantic"

    def __post_init__(self) -> None:
        self.visits: dict[tuple[int, int], int] = {}

    def reset(self) -> None:
        self.visits.clear()

    def _candidate_targets(self, env) -> list[tuple[str, ObjectRef, str | None]]:
        s = snapshot(env)
        target = mission_target(s)
        candidates: list[tuple[str, ObjectRef, str | None]] = []
        if target is not None:
            interaction = "pickup" if target.type in {"key", "ball", "box"} else "toggle" if target.type == "door" else None
            candidates.append(("final", target, interaction))

        doors = [d for d in objects_of(s, "door") if not d.is_open]
        keys = objects_of(s, "key")
        has_key = s.carrying_type == "key"
        if any(bool(d.is_locked) for d in doors) and not has_key:
            candidates.extend(("key", k, "pickup") for k in keys)
        if has_key or any(not bool(d.is_locked) for d in doors):
            candidates.extend(("door", d, "toggle") for d in doors)
        return candidates

    def _prerequisite_value(self, label: str, env, target: ObjectRef) -> float:
        s = snapshot(env)
        doors = [d for d in objects_of(s, "door") if not d.is_open]
        locked = any(bool(d.is_locked) for d in doors)
        has_key = s.carrying_type == "key"
        final = mission_target(s)
        final_reachable = final is not None and distance_to_interact(s, final) < math.inf
        if label == "key":
            return 1.0 if locked and not has_key else 0.0
        if label == "door":
            return 1.0 if doors and (has_key or not locked) and not final_reachable else 0.2
        if label == "final":
            return 1.0 if final_reachable else 0.05
        return 0.0

    def act(self, env) -> int:
        s = snapshot(env)
        self.visits[s.agent_pos] = self.visits.get(s.agent_pos, 0) + 1

        # Resource-release transition: after a key has served its prerequisite
        # role, free the carrying slot so a final box/ball can be collected.
        final_target = mission_target(s)
        doors = objects_of(s, "door")
        if (
            s.carrying_type == "key"
            and final_target is not None
            and final_target.type in {"box", "ball"}
            and all(bool(d.is_open) for d in doors)
        ):
            front = _front_object(env)
            if front is None:
                return min(DROP, env.action_space.n - 1)
            return LEFT

        candidates = self._candidate_targets(env)
        if not candidates:
            return LEFT

        best_target: tuple[float, ObjectRef, str | None] | None = None
        for label, target, interaction in candidates:
            dist = distance_to_interact(s, target)
            if not math.isfinite(dist):
                continue
            prereq = self._prerequisite_value(label, env, target)
            progress = 1.0 / (1.0 + dist)
            counterfactual_capacity = abstract_goal_capacity(s)
            if label == "key":
                counterfactual_capacity = min(1.0, counterfactual_capacity + 0.15)
            elif label == "door":
                counterfactual_capacity = min(1.0, counterfactual_capacity + 0.20)
            risk = hazard_proximity(s, target.pos)
            novelty = 1.0 / (1.0 + self.visits.get(target.pos, 0))
            score = (
                self.weights.prerequisite * prereq
                + self.weights.goal_progress * progress
                + self.weights.capacity * counterfactual_capacity
                + self.weights.safety * (1.0 - risk)
                + self.weights.novelty * novelty
                - self.weights.cost * dist
            )
            item = (score, target, interaction)
            if best_target is None or item[0] > best_target[0]:
                best_target = item

        if best_target is None:
            return LEFT
        _, target, interaction = best_target
        action = _action_toward(env, target, interaction)

        # Conservative safety override for dynamic obstacles and lava.
        if action == FORWARD:
            front = _front_object(env)
            if front is not None and front.type in {"lava", "ball", "box", "wall"}:
                action = LEFT
            elif front is not None and front.type == "door" and not front.is_open:
                action = TOGGLE if env.action_space.n > TOGGLE else LEFT
        return int(min(action, env.action_space.n - 1))
