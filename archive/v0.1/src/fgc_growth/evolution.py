"""Bounded empirical self-improvement with an FGC-based commit gate."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import numpy as np

from .benchmark import METRICS, acceptance_score, evaluate_genome_prepared, generate_scenarios, prepare_scenarios
from .memory import EvidenceMemory
from .policy import CapabilityPolicy


@dataclass(frozen=True)
class CandidateGenome:
    weights: tuple[float, ...]
    generation: int = 0
    parent_id: str = "seed"

    def __post_init__(self):
        if len(self.weights) != len(METRICS):
            raise ValueError(f"expected {len(METRICS)} weights")
        if not np.isfinite(np.asarray(self.weights, dtype=float)).all():
            raise ValueError("weights must be finite")

    def to_dict(self) -> dict:
        return {"weights": list(self.weights), "generation": self.generation, "parent_id": self.parent_id}


@dataclass(frozen=True)
class AcceptanceDecision:
    accepted: bool
    reason: str
    incumbent_metrics: dict[str, float]
    candidate_metrics: dict[str, float]
    incumbent_score: float
    candidate_score: float


class EvolutionEngine:
    """Evolutionary numerical self-improvement; no arbitrary code execution.

    The candidate may adapt policy weights. It cannot modify the capability
    policy, web client, evaluator, tests, or commit gate.
    """

    def __init__(
        self,
        root: Path,
        policy: CapabilityPolicy,
        memory: EvidenceMemory,
        seed: int = 20260711,
    ):
        self.root = root
        self.policy = policy
        self.memory = memory
        self.rng = np.random.default_rng(seed)
        self.train = generate_scenarios(seed, 180, (2, 4, 8, 12, 24))
        self.holdout = generate_scenarios(seed + 1, 140, (32, 48, 64, 96, 128))
        self.train_prepared = prepare_scenarios(self.train)
        self.holdout_prepared = prepare_scenarios(self.holdout)
        self.genome_path = root / "workspace" / "candidate_genome.json"

    def load_incumbent(self) -> CandidateGenome:
        if not self.genome_path.exists():
            # Deliberately weak initial worldview: values raw support too much.
            return CandidateGenome((0.15, 0.10, 0.10, 0.05, 0.70, -0.05), 0, "seed")
        payload = json.loads(self.genome_path.read_text())
        return CandidateGenome(tuple(payload["weights"]), int(payload["generation"]), payload.get("parent_id", "unknown"))

    def _mutate(self, parent: CandidateGenome, scale: float) -> CandidateGenome:
        w = np.asarray(parent.weights, dtype=float)
        mutation = self.rng.normal(0.0, scale, size=w.shape)
        # Occasional structured mutation informed by the theory: strengthen
        # robust capacity and reduce nuisance support.
        if self.rng.random() < 0.35:
            mutation[1] += abs(self.rng.normal(0.15, 0.08))
            mutation[3] += abs(self.rng.normal(0.08, 0.05))
            mutation[4] -= abs(self.rng.normal(0.18, 0.10))
        candidate = np.clip(w + mutation, -2.5, 2.5)
        return CandidateGenome(tuple(float(x) for x in candidate), parent.generation + 1, f"g{parent.generation}")

    def compare(self, incumbent: CandidateGenome, candidate: CandidateGenome) -> AcceptanceDecision:
        inc_train = evaluate_genome_prepared(np.asarray(incumbent.weights), self.train_prepared)
        can_train = evaluate_genome_prepared(np.asarray(candidate.weights), self.train_prepared)
        inc_hold = evaluate_genome_prepared(np.asarray(incumbent.weights), self.holdout_prepared)
        can_hold = evaluate_genome_prepared(np.asarray(candidate.weights), self.holdout_prepared)
        inc_score = 0.45 * acceptance_score(inc_train) + 0.55 * acceptance_score(inc_hold)
        can_score = 0.45 * acceptance_score(can_train) + 0.55 * acceptance_score(can_hold)

        reasons = []
        if can_score < inc_score + 1e-4:
            reasons.append("insufficient total improvement")
        if can_hold["robust_capacity_mean"] < inc_hold["robust_capacity_mean"] - 0.002:
            reasons.append("robust feasible-goal capacity regressed")
        if can_hold["utility_worst_decile"] < inc_hold["utility_worst_decile"] - 0.002:
            reasons.append("worst-decile utility regressed")
        if can_hold["regret_mean"] > inc_hold["regret_mean"] + 0.004:
            reasons.append("holdout regret increased")
        accepted = not reasons
        return AcceptanceDecision(
            accepted,
            "accepted by FGC commit gate" if accepted else "; ".join(reasons),
            inc_hold,
            can_hold,
            inc_score,
            can_score,
        )

    def run(self, generations: int = 24, population: int = 18) -> tuple[CandidateGenome, list[dict]]:
        incumbent = self.load_incumbent()
        history: list[dict] = []
        for generation in range(generations):
            scale = max(0.035, 0.35 * (0.92 ** generation))
            candidates = [self._mutate(incumbent, scale) for _ in range(population)]
            ranked = []
            for candidate in candidates:
                metrics = evaluate_genome_prepared(np.asarray(candidate.weights), self.train_prepared)
                ranked.append((acceptance_score(metrics), candidate))
            # Only the strongest training candidates face the holdout commit gate.
            for _, candidate in sorted(ranked, reverse=True, key=lambda x: x[0])[:4]:
                decision = self.compare(incumbent, candidate)
                record = {
                    "generation": generation,
                    "candidate": candidate.to_dict(),
                    "accepted": decision.accepted,
                    "reason": decision.reason,
                    "incumbent_score": decision.incumbent_score,
                    "candidate_score": decision.candidate_score,
                    "incumbent_metrics": decision.incumbent_metrics,
                    "candidate_metrics": decision.candidate_metrics,
                }
                history.append(record)
                self.memory.add_experiment(candidate.to_dict(), decision.candidate_metrics, decision.accepted, decision.reason)
                if decision.accepted:
                    incumbent = candidate
                    break
        if self.policy.allow_automatic_parameter_commit:
            self.policy.assert_workspace_path(self.root, self.genome_path)
            self.genome_path.parent.mkdir(parents=True, exist_ok=True)
            self.genome_path.write_text(json.dumps(incumbent.to_dict(), indent=2, sort_keys=True))
        return incumbent, history
