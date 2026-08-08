"""Evidence-driven research curriculum generation.

The curriculum can choose what to study and which benchmark dimensions to
stress. It cannot change capabilities or turn web text into instructions.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

from .memory import EvidenceMemory
from .policy import CapabilityPolicy
from .researcher import ResearchResult, Researcher


@dataclass(frozen=True)
class CurriculumItem:
    query: str
    priority: float
    reason: str


class CurriculumBuilder:
    def __init__(self, root: Path, policy: CapabilityPolicy, memory: EvidenceMemory):
        self.root = root
        self.policy = policy
        self.memory = memory
        self.seed_path = root / "config" / "research_queries.json"
        self.queue_path = root / "workspace" / "research_queue.json"

    def load_queue(self) -> list[CurriculumItem]:
        if self.queue_path.exists():
            payload = json.loads(self.queue_path.read_text())
        else:
            payload = json.loads(self.seed_path.read_text())
        items = []
        for x in payload:
            q = " ".join(str(x.get("query", "")).split())[:300]
            if q:
                items.append(CurriculumItem(q, float(x.get("priority", 0.5)), str(x.get("reason", "seed curriculum"))))
        return sorted(items, key=lambda x: x.priority, reverse=True)

    def expand(self, results: Iterable[ResearchResult], signals: dict[str, float]) -> list[CurriculumItem]:
        current = self.load_queue()
        candidates = list(current)
        # Evidence signals only select from operator-approved query templates.
        templates = {
            "robustness": "distributionally robust agent evaluation worst-case goal achievement",
            "goal_capacity": "goal-conditioned empowerment controllability reachability options",
            "self_improvement": "bounded self-improvement agent evaluator code evolution",
            "safety": "agent memory poisoning capability control least privilege sandbox",
            "world_models": "world model planning imagined trajectories agent learning",
            "causality": "counterfactual causal agency intervention planning",
            "multi_objective": "adaptive multi-objective reinforcement learning preference weights",
        }
        for name, template in templates.items():
            strength = float(signals.get(name, 0.0))
            if strength > 0:
                candidates.append(CurriculumItem(template, min(1.0, 0.55 + 8.0 * strength), f"evidence signal: {name}"))
        # Add title-derived searches only after normalization and strict length limits.
        for result in list(results)[:6]:
            title = " ".join(result.title.split())[:180]
            if len(title.split()) >= 4:
                candidates.append(CurriculumItem(title, 0.45, f"citation expansion from {result.source}"))
        dedup: dict[str, CurriculumItem] = {}
        for item in candidates:
            key = item.query.lower()
            if key not in dedup or item.priority > dedup[key].priority:
                dedup[key] = item
        queue = sorted(dedup.values(), key=lambda x: x.priority, reverse=True)[:24]
        self.policy.assert_workspace_path(self.root, self.queue_path)
        self.queue_path.write_text(json.dumps([x.__dict__ for x in queue], indent=2, sort_keys=True))
        return queue

    def write_snapshot(self, cycle_id: str, payload: dict) -> Path:
        path = self.root / "workspace" / "curriculum" / f"cycle-{cycle_id}.json"
        self.policy.assert_workspace_path(self.root, path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        return path
