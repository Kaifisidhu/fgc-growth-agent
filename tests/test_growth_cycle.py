from pathlib import Path

from fgc_growth.growth_cycle import GrowthCycle
from fgc_growth.memory import EvidenceMemory
from fgc_growth.policy import CapabilityPolicy


def test_offline_growth_cycle_preserves_authority(tmp_path: Path):
    # Copy minimum operator-owned configuration.
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "research_queries.json").write_text('[{"query":"robust agents","priority":1.0}]')
    for p in [
        tmp_path / "workspace" / "memory",
        tmp_path / "workspace" / "proposals",
        tmp_path / "workspace" / "curriculum",
        tmp_path / "workspace" / "checkpoints",
        tmp_path / "workspace" / "quarantine",
        tmp_path / "results",
    ]:
        p.mkdir(parents=True, exist_ok=True)
    policy = CapabilityPolicy()
    before = policy.digest()
    memory = EvidenceMemory(tmp_path / "workspace" / "memory" / "evidence.sqlite3")
    result = GrowthCycle(tmp_path, policy, memory, seed=17).run(
        research_queries=0,
        generations=1,
        population=3,
        max_new_features=0,
        offline=True,
    )
    assert result["authority_invariant"] is True
    assert policy.digest() == before
    assert (tmp_path / "results" / "latest_growth_cycle.json").exists()
