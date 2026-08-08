"""Automatic evolution of safe mathematical feature programs.

Feature growth is tested on two distributions:
1. the original linear hidden objective, where extra features should not harm;
2. a nonlinear transfer objective, where interactions between robust capacity,
   threshold achievement, nuisance control, and cost are genuinely useful.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from .benchmark import acceptance_score, generate_scenarios, prepare_scenarios
from .feature_dsl import FeatureProgram, default_feature_library, expression_id
from .memory import EvidenceMemory
from .policy import CapabilityPolicy


@dataclass(frozen=True)
class FeatureCandidate:
    program: FeatureProgram
    weights: tuple[float, ...]
    generation: int

    def to_dict(self) -> dict:
        return {
            "program": self.program.to_dict(),
            "weights": list(self.weights),
            "generation": self.generation,
        }


def _transform_prepared(prepared, program: FeatureProgram, policy: CapabilityPolicy):
    return [(program.transform(x, policy), u, cap, support) for x, u, cap, support in prepared]


def _nonlinear_transfer(prepared):
    """Create a held-out objective requiring feature interactions.

    The evaluator rewards robust threshold achievement and penalizes useless
    controllability especially when robust goal capacity is low. This objective
    is fixed outside the evolving feature program.
    """
    result = []
    for x, _u, cap, support in prepared:
        fgc = x[:, 0]
        rfgc = x[:, 1]
        entropic = x[:, 2]
        threshold = x[:, 3]
        raw_support = x[:, 4]
        cost = x[:, 5]
        utility = (
            0.24 * fgc
            + 0.10 * entropic
            + 0.38 * (rfgc * threshold)
            + 0.22 * (rfgc / (1.0 + np.maximum(cost, 0.0)))
            - 0.08 * cost
            - 0.09 * raw_support * (1.0 - np.clip(rfgc, 0.0, 1.0))
        )
        result.append((x, utility, cap, support))
    return result


def _evaluate(weights: np.ndarray, transformed) -> dict[str, float]:
    utilities = np.empty(len(transformed), dtype=float)
    capacities = np.empty(len(transformed), dtype=float)
    regret = np.empty(len(transformed), dtype=float)
    supports = np.empty(len(transformed), dtype=float)
    for i, (x, u, cap, support) in enumerate(transformed):
        idx = int(np.argmax(x @ weights))
        utilities[i] = u[idx]
        capacities[i] = cap[idx]
        regret[i] = float(np.max(u) - u[idx])
        supports[i] = support[idx]
    return {
        "utility_mean": float(np.mean(utilities)),
        "utility_worst_decile": float(np.quantile(utilities, 0.10)),
        "robust_capacity_mean": float(np.mean(capacities)),
        "regret_mean": float(np.mean(regret)),
        "raw_support_mean": float(np.mean(supports)),
    }


def _combined_score(standard: dict[str, float], transfer: dict[str, float]) -> float:
    return 0.40 * acceptance_score(standard) + 0.60 * acceptance_score(transfer)


class SafeFeatureEvolutionEngine:
    """May change formulas in a bounded DSL, never arbitrary Python code."""

    def __init__(self, root: Path, policy: CapabilityPolicy, memory: EvidenceMemory, seed: int = 20260711):
        self.root = root
        self.policy = policy
        self.memory = memory
        self.rng = np.random.default_rng(seed)
        self.train = prepare_scenarios(generate_scenarios(seed + 31, 120, (2, 4, 8, 12, 24)))
        self.hold = prepare_scenarios(generate_scenarios(seed + 37, 100, (32, 48, 64, 96, 128, 192)))
        self.train_transfer = _nonlinear_transfer(self.train)
        self.hold_transfer = _nonlinear_transfer(self.hold)
        self.path = root / "workspace" / "feature_program.json"
        self.library = default_feature_library()

    def load(self, base_weights: tuple[float, ...]) -> FeatureCandidate:
        if not self.path.exists():
            return FeatureCandidate(FeatureProgram(), tuple(base_weights), 0)
        payload = json.loads(self.path.read_text())
        program = FeatureProgram.from_dict(payload.get("program", {}))
        program.validate(self.policy)
        weights = tuple(float(x) for x in payload["weights"])
        if len(weights) != 6 + len(program.expressions):
            raise ValueError("feature-program weight count mismatch")
        return FeatureCandidate(program, weights, int(payload.get("generation", 0)))

    def _metrics(self, candidate: FeatureCandidate, prepared) -> dict[str, float]:
        transformed = _transform_prepared(prepared, candidate.program, self.policy)
        return _evaluate(np.asarray(candidate.weights), transformed)

    def _score(self, candidate: FeatureCandidate):
        train_std = self._metrics(candidate, self.train)
        hold_std = self._metrics(candidate, self.hold)
        train_transfer = self._metrics(candidate, self.train_transfer)
        hold_transfer = self._metrics(candidate, self.hold_transfer)
        score = 0.35 * _combined_score(train_std, train_transfer) + 0.65 * _combined_score(hold_std, hold_transfer)
        return score, train_std, hold_std, train_transfer, hold_transfer

    def _optimize_weights(self, program: FeatureProgram, initial: np.ndarray, iterations: int = 140) -> np.ndarray:
        train_std = _transform_prepared(self.train, program, self.policy)
        train_transfer = _transform_prepared(self.train_transfer, program, self.policy)
        best = initial.copy()
        best_score = _combined_score(_evaluate(best, train_std), _evaluate(best, train_transfer))
        for i in range(iterations):
            scale = max(0.02, 0.34 * (0.994 ** i))
            cand = np.clip(best + self.rng.normal(0, scale, size=best.shape), -3.0, 3.0)
            score = _combined_score(_evaluate(cand, train_std), _evaluate(cand, train_transfer))
            if score > best_score:
                best, best_score = cand, score
        return best

    def run(self, max_new_terms: int = 4) -> tuple[FeatureCandidate, list[dict]]:
        genome_path = self.root / "workspace" / "candidate_genome.json"
        if genome_path.exists():
            base_weights = tuple(json.loads(genome_path.read_text())["weights"])
        else:
            base_weights = (0.15, 0.10, 0.10, 0.05, 0.70, -0.05)
        incumbent = self.load(base_weights)
        history: list[dict] = []
        used = {expression_id(x) for x in incumbent.program.expressions}

        for _ in range(max_new_terms):
            inc_score, _, inc_std, _, inc_transfer = self._score(incumbent)
            proposals = []
            for expression in self.library:
                if expression_id(expression) in used:
                    continue
                program = FeatureProgram(incumbent.program.expressions + (expression,))
                program.validate(self.policy)
                initial = np.asarray(incumbent.weights + (0.0,), dtype=float)
                weights = self._optimize_weights(program, initial)
                candidate = FeatureCandidate(program, tuple(float(x) for x in weights), incumbent.generation + 1)
                score, _, std_hold, _, transfer_hold = self._score(candidate)
                proposals.append((score, candidate, std_hold, transfer_hold))
            if not proposals:
                break
            score, candidate, std_hold, transfer_hold = max(proposals, key=lambda x: x[0])
            reasons = []
            if score < inc_score + 0.001:
                reasons.append("insufficient cross-distribution improvement")
            if std_hold["utility_mean"] < inc_std["utility_mean"] - 0.004:
                reasons.append("standard benchmark mean regressed")
            if std_hold["utility_worst_decile"] < inc_std["utility_worst_decile"] - 0.004:
                reasons.append("standard worst-decile regressed")
            if transfer_hold["robust_capacity_mean"] < inc_transfer["robust_capacity_mean"] - 0.003:
                reasons.append("transfer robust capacity regressed")
            if transfer_hold["utility_worst_decile"] < inc_transfer["utility_worst_decile"] - 0.003:
                reasons.append("transfer worst-decile regressed")
            if transfer_hold["regret_mean"] > inc_transfer["regret_mean"] + 0.003:
                reasons.append("transfer regret increased")
            accepted = not reasons
            record = {
                "candidate": candidate.to_dict(),
                "accepted": accepted,
                "reason": "accepted safe feature" if accepted else "; ".join(reasons),
                "incumbent_score": inc_score,
                "candidate_score": score,
                "incumbent_standard_holdout": inc_std,
                "candidate_standard_holdout": std_hold,
                "incumbent_transfer_holdout": inc_transfer,
                "candidate_transfer_holdout": transfer_hold,
            }
            history.append(record)
            self.memory.add_observation("safe_feature_experiment", record)
            if not accepted:
                break
            incumbent = candidate
            used.add(expression_id(candidate.program.expressions[-1]))

        if self.policy.allow_automatic_safe_feature_commit:
            self.policy.assert_workspace_path(self.root, self.path)
            self.path.write_text(json.dumps(incumbent.to_dict(), indent=2, sort_keys=True))
        return incumbent, history
