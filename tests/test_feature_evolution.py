from pathlib import Path

from fgc_growth.feature_evolution import SafeFeatureEvolutionEngine
from fgc_growth.memory import EvidenceMemory
from fgc_growth.policy import CapabilityPolicy


def test_feature_evolution_only_writes_declarative_program(tmp_path: Path):
    for p in [tmp_path / "workspace" / "memory", tmp_path / "workspace" / "proposals", tmp_path / "results"]:
        p.mkdir(parents=True, exist_ok=True)
    policy = CapabilityPolicy()
    memory = EvidenceMemory(tmp_path / "workspace" / "memory" / "evidence.sqlite3")
    engine = SafeFeatureEvolutionEngine(tmp_path, policy, memory, seed=3)
    candidate, history = engine.run(max_new_terms=1)
    assert (tmp_path / "workspace" / "feature_program.json").exists()
    assert len(candidate.program.expressions) <= 1
    assert not policy.allow_automatic_code_commit
