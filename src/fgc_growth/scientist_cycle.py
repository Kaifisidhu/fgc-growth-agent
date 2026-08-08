"""Portfolio-driven self-improvement cycle with provenance and canary records."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import time

from .experiment_scheduler import (
    BayesianPortfolioScheduler, ExperimentArchive, ExperimentCandidate, ExperimentOutcome,
)
from .frontier_autocoder import run_frontier_autocode_cycle
from .growth_cycle import GrowthCycle
from .memory import EvidenceMemory
from .policy import CapabilityPolicy
from .provenance import HashChainLedger


def run_scientist_cycle(
    root: Path,
    policy: CapabilityPolicy,
    *,
    backend: str = "auto",
    allow_local_test_backend: bool = False,
    seed: int = 20260711,
    offline: bool = False,
) -> dict:
    root = root.resolve()
    before = policy.digest()
    ledger = HashChainLedger(root / "workspace" / "provenance" / "growth_ledger.jsonl")
    archive = ExperimentArchive(root / "workspace" / "experiment_archive" / "outcomes.json")
    scheduler = BayesianPortfolioScheduler(archive)
    memory = EvidenceMemory(root / "workspace" / "memory" / "evidence.sqlite3")

    cycle_stamp = int(time.time())
    candidates = [
        ExperimentCandidate(
            experiment_id=f"frontier-router-{seed}-{cycle_stamp}", family="contextual_router",
            expected_gain=0.018, epistemic_uncertainty=0.018, cost=0.42, risk=0.08,
            descriptor=(0.85, 0.65, 0.35), rationale="nonlinear uncertainty-aware router",
        ),
        ExperimentCandidate(
            experiment_id=f"formula-growth-{seed}", family="safe_formula",
            expected_gain=0.006, epistemic_uncertainty=0.010, cost=0.25, risk=0.03,
            descriptor=(0.45, 0.75, 0.15), rationale="bounded formula discovery",
        ),
        ExperimentCandidate(
            experiment_id=f"parameter-growth-{seed}", family="numerical_genome",
            expected_gain=0.004, epistemic_uncertainty=0.007, cost=0.18, risk=0.02,
            descriptor=(0.25, 0.35, 0.10), rationale="low-cost numerical optimization",
        ),
    ]
    selected = scheduler.select(candidates, budget=2)
    ledger.append("cycle_started", {"seed": seed, "selected": [asdict(x) for x in selected], "policy": before})

    model_cycle = GrowthCycle(root, policy, memory, seed=seed).run(
        research_queries=3, max_results_per_source=3, generations=18,
        population=16, max_new_features=2, offline=offline,
    )
    frontier = None
    if any(item.family == "contextual_router" for item in selected):
        frontier = run_frontier_autocode_cycle(
            root, policy, backend, allow_local_test_backend, seed=seed, members=13,
        )
        experiment = frontier["experiment"]
        # The code-lab record contains the parsed metric separately; load it.
        record = json.loads(Path(experiment["result_path"]).read_text())
        metric = float(record.get("observed_metric") or 0.0)
        archive.add(ExperimentOutcome(
            experiment_id=f"frontier-router-{seed}-{cycle_stamp}", family="contextual_router",
            score_gain=metric, robustness_gain=max(metric, 0.0),
            information_gain=0.02, cost=0.42, passed=bool(experiment["auto_promoted"]),
            descriptor=(0.85, 0.65, 0.35),
        ))

    after = policy.digest()
    if before != after:
        raise RuntimeError("authority invariance violated during scientist cycle")
    ledger.append("cycle_completed", {
        "seed": seed,
        "policy": after,
        "frontier_promoted": bool(frontier and frontier["experiment"]["auto_promoted"]),
        "archive_coverage": archive.diversity_coverage(),
    })
    valid, ledger_message = ledger.verify()
    payload = {
        "cycle_id": f"scientist-{int(time.time())}-{seed}",
        "authority_invariant": True,
        "policy_digest": after,
        "selected_experiments": [asdict(x) for x in selected],
        "model_cycle": model_cycle,
        "frontier_cycle": frontier,
        "archive_coverage": archive.diversity_coverage(),
        "provenance_valid": valid,
        "provenance_message": ledger_message,
    }
    output = root / "results" / "latest_scientist_cycle.json"
    policy.assert_workspace_path(root, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    payload["result_path"] = str(output)
    return payload
