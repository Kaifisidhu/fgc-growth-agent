"""Bayesian experiment scheduling with a diversity-preserving archive.

The scheduler asks a scientific question before running more code: which bounded
experiment is likely to provide the most useful information per unit cost, while
keeping the research portfolio diverse?  It does not grant capabilities or
execute proposals; it only ranks already-authorized experiment descriptions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
import json
import math

import numpy as np


@dataclass(frozen=True)
class ExperimentCandidate:
    experiment_id: str
    family: str
    expected_gain: float
    epistemic_uncertainty: float
    cost: float
    risk: float
    descriptor: tuple[float, ...]
    rationale: str = ""


@dataclass(frozen=True)
class ExperimentOutcome:
    experiment_id: str
    family: str
    score_gain: float
    robustness_gain: float
    information_gain: float
    cost: float
    passed: bool
    descriptor: tuple[float, ...]


class ExperimentArchive:
    """Append-only outcome archive plus MAP-Elites-style behavior cells."""

    def __init__(self, path: Path, bins: int = 6) -> None:
        self.path = path
        self.bins = bins
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._outcomes: list[ExperimentOutcome] = []
        if self.path.exists():
            payload = json.loads(self.path.read_text())
            self._outcomes = [ExperimentOutcome(**item) for item in payload.get("outcomes", [])]

    @property
    def outcomes(self) -> tuple[ExperimentOutcome, ...]:
        return tuple(self._outcomes)

    def add(self, outcome: ExperimentOutcome) -> None:
        if any(item.experiment_id == outcome.experiment_id for item in self._outcomes):
            raise ValueError(f"duplicate experiment id: {outcome.experiment_id}")
        self._outcomes.append(outcome)
        self._save()

    def _save(self) -> None:
        self.path.write_text(json.dumps({"outcomes": [asdict(x) for x in self._outcomes]}, indent=2, sort_keys=True))

    def family_stats(self, family: str) -> tuple[float, float, int]:
        values = np.asarray([x.score_gain for x in self._outcomes if x.family == family], dtype=float)
        if not len(values):
            return 0.0, 1.0, 0
        mean = float(values.mean())
        uncertainty = float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.5
        return mean, max(uncertainty, 0.02), len(values)

    def _cell(self, descriptor: tuple[float, ...]) -> tuple[int, ...]:
        return tuple(int(np.clip(value, 0.0, 0.999999) * self.bins) for value in descriptor)

    def elites(self) -> dict[tuple[int, ...], ExperimentOutcome]:
        cells: dict[tuple[int, ...], ExperimentOutcome] = {}
        for outcome in self._outcomes:
            cell = self._cell(outcome.descriptor)
            quality = outcome.score_gain + 0.6 * outcome.robustness_gain + 0.25 * outcome.information_gain
            incumbent = cells.get(cell)
            if incumbent is None:
                cells[cell] = outcome
                continue
            incumbent_quality = (
                incumbent.score_gain + 0.6 * incumbent.robustness_gain + 0.25 * incumbent.information_gain
            )
            if quality > incumbent_quality:
                cells[cell] = outcome
        return cells

    def diversity_coverage(self) -> float:
        if not self._outcomes:
            return 0.0
        dimensions = len(self._outcomes[0].descriptor)
        return len(self.elites()) / float(self.bins ** dimensions)


class BayesianPortfolioScheduler:
    def __init__(
        self,
        archive: ExperimentArchive,
        *,
        exploration_weight: float = 0.75,
        novelty_weight: float = 0.45,
        information_weight: float = 0.40,
        cost_weight: float = 0.30,
        risk_weight: float = 0.80,
    ) -> None:
        self.archive = archive
        self.exploration_weight = exploration_weight
        self.novelty_weight = novelty_weight
        self.information_weight = information_weight
        self.cost_weight = cost_weight
        self.risk_weight = risk_weight

    def novelty(self, descriptor: tuple[float, ...]) -> float:
        prior = [np.asarray(item.descriptor, dtype=float) for item in self.archive.outcomes]
        point = np.asarray(descriptor, dtype=float)
        if not prior:
            return 1.0
        distances = np.asarray([np.linalg.norm(point - other) for other in prior])
        k = min(5, len(distances))
        return float(np.partition(distances, k - 1)[:k].mean() / math.sqrt(len(point)))

    def score(self, candidate: ExperimentCandidate) -> float:
        family_mean, family_uncertainty, count = self.archive.family_stats(candidate.family)
        shrink = count / (count + 3.0)
        posterior_mean = shrink * family_mean + (1.0 - shrink) * candidate.expected_gain
        uncertainty = math.sqrt(family_uncertainty ** 2 + candidate.epistemic_uncertainty ** 2)
        return (
            posterior_mean
            + self.exploration_weight * uncertainty
            + self.novelty_weight * self.novelty(candidate.descriptor)
            + self.information_weight * candidate.epistemic_uncertainty
            - self.cost_weight * candidate.cost
            - self.risk_weight * candidate.risk
        )

    def select(self, candidates: Iterable[ExperimentCandidate], budget: int = 3) -> list[ExperimentCandidate]:
        remaining = list(candidates)
        selected: list[ExperimentCandidate] = []
        while remaining and len(selected) < budget:
            def portfolio_score(candidate: ExperimentCandidate) -> float:
                base = self.score(candidate)
                if not selected:
                    return base
                point = np.asarray(candidate.descriptor)
                separation = min(np.linalg.norm(point - np.asarray(item.descriptor)) for item in selected)
                return base + 0.30 * float(separation)

            winner = max(remaining, key=portfolio_score)
            selected.append(winner)
            remaining.remove(winner)
        return selected
