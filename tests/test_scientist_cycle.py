from pathlib import Path

from fgc_growth.policy import CapabilityPolicy
from fgc_growth.scientist_cycle import run_scientist_cycle


def test_scientist_cycle_initializes_stamp_and_preserves_authority(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "fgc_growth.scientist_cycle.BayesianPortfolioScheduler.select",
        lambda self, candidates, budget: [],
    )
    monkeypatch.setattr(
        "fgc_growth.scientist_cycle.GrowthCycle.run",
        lambda self, **kwargs: {"smoke": True},
    )
    policy = CapabilityPolicy()
    result = run_scientist_cycle(
        tmp_path, policy, backend="local-test",
        allow_local_test_backend=True, offline=True, seed=91,
    )
    assert result["authority_invariant"] is True
    assert result["provenance_valid"] is True
    assert result["model_cycle"] == {"smoke": True}
    assert Path(result["result_path"]).exists()
