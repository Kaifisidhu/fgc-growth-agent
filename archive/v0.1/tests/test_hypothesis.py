from pathlib import Path
from fgc_growth.hypothesis import propose_feature_upgrade
from fgc_growth.memory import EvidenceMemory
from fgc_growth.policy import CapabilityPolicy


def test_proposal_is_not_auto_committed(tmp_path: Path):
    (tmp_path / "workspace" / "memory").mkdir(parents=True)
    (tmp_path / "workspace" / "proposals").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    memory = EvidenceMemory(tmp_path / "workspace" / "memory" / "evidence.sqlite3")
    policy = CapabilityPolicy()
    path = propose_feature_upgrade(tmp_path, policy, memory)
    assert path.suffix == ".proposal"
    assert "HUMAN REVIEW REQUIRED" in path.read_text()
    assert not policy.allow_automatic_code_commit
