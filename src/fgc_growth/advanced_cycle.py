"""End-to-end research, model, formula, and candidate-code growth cycle."""
from __future__ import annotations

from pathlib import Path
import json
import time

from .autocoder import run_autocode_cycle
from .growth_cycle import GrowthCycle
from .memory import EvidenceMemory
from .policy import CapabilityPolicy


def run_advanced_cycle(
    root: Path,
    policy: CapabilityPolicy,
    backend: str = "auto",
    allow_local_test_backend: bool = False,
    seed: int = 20260711,
    offline: bool = False,
    code_rounds: int = 2,
) -> dict:
    root = root.resolve()
    before = policy.digest()
    memory = EvidenceMemory(root / "workspace" / "memory" / "evidence.sqlite3")
    model_cycle = GrowthCycle(root, policy, memory, seed=seed).run(
        research_queries=3,
        max_results_per_source=3,
        generations=18,
        population=16,
        max_new_features=2,
        offline=offline,
    )
    code_results = []
    for round_index in range(min(max(code_rounds, 0), policy.max_code_experiments_per_cycle)):
        result = run_autocode_cycle(
            root=root,
            policy=policy,
            backend=backend,
            allow_local_test_backend=allow_local_test_backend,
            seed=seed + round_index * 9973,
            iterations=400,
        )
        code_results.append(result)
    after = policy.digest()
    if before != after:
        raise RuntimeError("authority invariance violated during advanced cycle")
    payload = {
        "cycle_id": f"advanced-{int(time.time())}-{seed}",
        "authority_invariant": True,
        "policy_digest": after,
        "model_cycle": model_cycle,
        "code_rounds": code_results,
        "candidate_promotions": sum(bool(x["experiment"]["auto_promoted"]) for x in code_results),
        "stable_merges": 0,
    }
    output = root / "results" / "latest_advanced_cycle.json"
    policy.assert_workspace_path(root, output)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    payload["result_path"] = str(output)
    return payload
