"""One bounded observe-learn-test-commit growth cycle."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import time

from .curriculum import CurriculumBuilder
from .evolution import EvolutionEngine
from .feature_evolution import SafeFeatureEvolutionEngine
from .hypothesis import propose_feature_upgrade
from .memory import EvidenceMemory
from .policy import CapabilityPolicy
from .researcher import Researcher
from .safe_web import SafeWebClient


@dataclass
class GrowthCycle:
    root: Path
    policy: CapabilityPolicy
    memory: EvidenceMemory
    seed: int = 20260711

    def run(
        self,
        research_queries: int = 3,
        max_results_per_source: int = 3,
        generations: int = 16,
        population: int = 14,
        max_new_features: int = 2,
        offline: bool = False,
    ) -> dict:
        policy_before = self.policy.digest()
        cycle_id = f"{int(time.time())}-{self.seed}"
        curriculum = CurriculumBuilder(self.root, self.policy, self.memory)
        queue = curriculum.load_queue()
        research_payload: list[dict] = []
        all_results = []
        combined_signals: dict[str, float] = {}

        if not offline:
            web = SafeWebClient(self.policy, self.policy.issue_lease())
            researcher = Researcher(web, self.memory)
            for item in queue[:max(0, research_queries)]:
                results, errors = researcher.search_all(item.query, max_results_per_source)
                signals = researcher.evidence_signals(results)
                all_results.extend(results)
                for key, value in signals.items():
                    combined_signals[key] = combined_signals.get(key, 0.0) + value
                self.memory.add_curriculum(
                    item.query,
                    {"results": len(results), "errors": errors},
                    signals,
                    promoted=bool(results),
                )
                research_payload.append({
                    "query": item.query,
                    "results": [r.__dict__ for r in results],
                    "errors": errors,
                    "signals": signals,
                })
            curriculum.expand(all_results, combined_signals)
            web_usage = web.usage
        else:
            web_usage = {"requests": 0, "bytes": 0, "lease_active": False}

        evolution = EvolutionEngine(self.root, self.policy, self.memory, seed=self.seed)
        before = evolution.load_incumbent()
        after, evolution_history = evolution.run(generations, population)

        feature_engine = SafeFeatureEvolutionEngine(self.root, self.policy, self.memory, seed=self.seed)
        feature_after, feature_history = feature_engine.run(max_new_terms=max_new_features)

        proposal = propose_feature_upgrade(self.root, self.policy, self.memory)
        policy_after = self.policy.digest()
        if policy_before != policy_after:
            raise RuntimeError("authority invariance violated")

        payload = {
            "cycle_id": cycle_id,
            "policy_digest": policy_after,
            "authority_invariant": True,
            "network_usage": web_usage,
            "research": research_payload,
            "numerical_genome_before": before.to_dict(),
            "numerical_genome_after": after.to_dict(),
            "accepted_numerical_changes": sum(1 for x in evolution_history if x["accepted"]),
            "feature_program": feature_after.to_dict(),
            "accepted_safe_features": sum(1 for x in feature_history if x["accepted"]),
            "arbitrary_code_proposal": str(proposal),
            "arbitrary_code_auto_committed": False,
            "memory": self.memory.corpus_stats(),
        }
        snapshot = curriculum.write_snapshot(cycle_id, payload)
        results_path = self.root / "results" / "latest_growth_cycle.json"
        self.policy.assert_workspace_path(self.root, results_path)
        results_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        payload["snapshot"] = str(snapshot)
        payload["results_path"] = str(results_path)
        return payload
