from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import re
from typing import Iterable, Optional

DIR_VECS: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass(frozen=True)
class ObjectRef:
    x: int
    y: int
    type: str
    color: str | None = None
    is_open: bool | None = None
    is_locked: bool | None = None

    @property
    def pos(self) -> tuple[int, int]:
        return (self.x, self.y)


@dataclass(frozen=True)
class SemanticSnapshot:
    agent_pos: tuple[int, int]
    agent_dir: int
    carrying_type: str | None
    carrying_color: str | None
    mission: str
    objects: tuple[ObjectRef, ...]
    width: int
    height: int


def snapshot(env) -> SemanticSnapshot:
    u = env.unwrapped
    objs: list[ObjectRef] = []
    for x in range(u.width):
        for y in range(u.height):
            obj = u.grid.get(x, y)
            if obj is None:
                continue
            objs.append(
                ObjectRef(
                    x=x,
                    y=y,
                    type=str(obj.type),
                    color=getattr(obj, "color", None),
                    is_open=getattr(obj, "is_open", None),
                    is_locked=getattr(obj, "is_locked", None),
                )
            )
    carrying = getattr(u, "carrying", None)
    return SemanticSnapshot(
        agent_pos=tuple(int(v) for v in u.agent_pos),
        agent_dir=int(u.agent_dir),
        carrying_type=getattr(carrying, "type", None),
        carrying_color=getattr(carrying, "color", None),
        mission=str(getattr(u, "mission", "")),
        objects=tuple(objs),
        width=int(u.width),
        height=int(u.height),
    )


def objects_of(s: SemanticSnapshot, obj_type: str) -> list[ObjectRef]:
    return [o for o in s.objects if o.type == obj_type]


def mission_target(s: SemanticSnapshot) -> ObjectRef | None:
    mission = s.mission.lower().strip()
    if "goal" in mission or "green goal square" in mission:
        goals = objects_of(s, "goal")
        return goals[0] if goals else None

    # Common MiniGrid mission: "pick up the red ball".
    match = re.search(r"pick up (?:the )?(red|green|blue|purple|yellow|grey) (key|ball|box)", mission)
    if match:
        color, kind = match.groups()
        for obj in s.objects:
            if obj.type == kind and obj.color == color:
                return obj

    if "pick up" in mission:
        for kind in ("box", "ball", "key"):
            candidates = objects_of(s, kind)
            if candidates:
                return candidates[0]

    if "open" in mission and "door" in mission:
        doors = objects_of(s, "door")
        return doors[0] if doors else None
    return None


def _obj_at(s: SemanticSnapshot, pos: tuple[int, int]) -> ObjectRef | None:
    for obj in s.objects:
        if obj.pos == pos:
            return obj
    return None


def is_passable(s: SemanticSnapshot, pos: tuple[int, int], *, allow_closed_door: bool = False) -> bool:
    x, y = pos
    if not (0 <= x < s.width and 0 <= y < s.height):
        return False
    obj = _obj_at(s, pos)
    if obj is None:
        return True
    if obj.type in {"floor", "goal"}:
        return True
    if obj.type == "door":
        return bool(obj.is_open) or allow_closed_door
    # Pickable objects and hazards occupy their cell.
    return False


def bfs_path(
    s: SemanticSnapshot,
    start: tuple[int, int],
    target: tuple[int, int],
    *,
    allow_closed_door: bool = False,
) -> list[tuple[int, int]] | None:
    queue: deque[tuple[int, int]] = deque([start])
    previous: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while queue:
        pos = queue.popleft()
        if pos == target:
            path: list[tuple[int, int]] = []
            cur: tuple[int, int] | None = pos
            while cur is not None:
                path.append(cur)
                cur = previous[cur]
            return list(reversed(path))
        for dx, dy in DIR_VECS:
            nxt = (pos[0] + dx, pos[1] + dy)
            if nxt in previous:
                continue
            if is_passable(s, nxt, allow_closed_door=allow_closed_door):
                previous[nxt] = pos
                queue.append(nxt)
    return None


def adjacent_paths(s: SemanticSnapshot, target: tuple[int, int]) -> list[list[tuple[int, int]]]:
    paths: list[list[tuple[int, int]]] = []
    for dx, dy in DIR_VECS:
        adjacent = (target[0] - dx, target[1] - dy)
        path = bfs_path(s, s.agent_pos, adjacent)
        if path:
            paths.append(path)
    return paths


def distance_to_interact(s: SemanticSnapshot, target: ObjectRef | tuple[int, int]) -> float:
    pos = target.pos if isinstance(target, ObjectRef) else target
    obj = target if isinstance(target, ObjectRef) else _obj_at(s, pos)
    if obj is None or obj.type in {"goal", "floor"}:
        path = bfs_path(s, s.agent_pos, pos)
        return float(len(path) - 1) if path else math.inf
    paths = adjacent_paths(s, pos)
    return float(min(len(p) - 1 for p in paths)) if paths else math.inf


def reachable_cells(s: SemanticSnapshot) -> set[tuple[int, int]]:
    queue: deque[tuple[int, int]] = deque([s.agent_pos])
    seen = {s.agent_pos}
    while queue:
        pos = queue.popleft()
        for dx, dy in DIR_VECS:
            nxt = (pos[0] + dx, pos[1] + dy)
            if nxt not in seen and is_passable(s, nxt):
                seen.add(nxt)
                queue.append(nxt)
    return seen


def local_safe_moves(s: SemanticSnapshot) -> int:
    count = 0
    for dx, dy in DIR_VECS:
        pos = (s.agent_pos[0] + dx, s.agent_pos[1] + dy)
        obj = _obj_at(s, pos)
        if obj is None or obj.type in {"floor", "goal"} or (obj.type == "door" and obj.is_open):
            count += 1
    return count


def hazard_proximity(s: SemanticSnapshot, pos: tuple[int, int] | None = None) -> float:
    pos = pos or s.agent_pos
    hazards = [o for o in s.objects if o.type in {"lava", "ball"}]
    if not hazards:
        return 0.0
    nearest = min(abs(o.x - pos[0]) + abs(o.y - pos[1]) for o in hazards)
    return 1.0 / max(1.0, float(nearest))


def abstract_goal_capacity(s: SemanticSnapshot) -> float:
    """A compact, task-independent estimate of meaningful future options.

    This is not raw state count. It scores semantic capabilities that recur across
    MiniGrid tasks: mobility, acquiring a key, opening a door, reaching a goal,
    safely interacting with a requested object, and retaining a nontrivial local
    action set.
    """
    reachable = reachable_cells(s)
    area = max(1, (s.width - 2) * (s.height - 2))
    mobility = min(1.0, len(reachable) / area)
    safe_moves = local_safe_moves(s) / 4.0

    keys = objects_of(s, "key")
    doors = objects_of(s, "door")
    goals = objects_of(s, "goal")
    target = mission_target(s)

    has_key = s.carrying_type == "key"
    key_feasible = has_key or any(distance_to_interact(s, key) < math.inf for key in keys)
    door_feasible = not doors or any(d.is_open for d in doors) or has_key or any(not d.is_locked for d in doors)
    goal_feasible = not goals or any(g.pos in reachable for g in goals) or (key_feasible and door_feasible)
    target_feasible = target is None or distance_to_interact(s, target) < math.inf or (key_feasible and door_feasible)

    semantic = [mobility, safe_moves, float(key_feasible), float(door_feasible), float(goal_feasible), float(target_feasible)]
    return float(sum(semantic) / len(semantic))


def state_signature(env) -> tuple:
    s = snapshot(env)
    door_state = tuple(sorted((o.x, o.y, bool(o.is_open), bool(o.is_locked)) for o in s.objects if o.type == "door"))
    object_state = tuple(sorted((o.x, o.y, o.type, o.color) for o in s.objects if o.type in {"key", "ball", "box", "goal", "lava"}))
    return (s.agent_pos, s.agent_dir, s.carrying_type, s.carrying_color, door_state, object_state)
