from fgc_growth.experiment_scheduler import (
    BayesianPortfolioScheduler, ExperimentArchive, ExperimentCandidate, ExperimentOutcome,
)


def test_scheduler_prefers_information_and_diversity(tmp_path):
    archive = ExperimentArchive(tmp_path / "archive.json")
    archive.add(ExperimentOutcome("old", "router", 0.01, 0.01, 0.01, 0.2, True, (0.1, 0.1)))
    scheduler = BayesianPortfolioScheduler(archive)
    candidates = [
        ExperimentCandidate("near", "router", 0.01, 0.01, 0.2, 0.1, (0.11, 0.11)),
        ExperimentCandidate("novel", "world_model", 0.01, 0.15, 0.2, 0.1, (0.9, 0.9)),
        ExperimentCandidate("risky", "world_model", 0.20, 0.20, 0.2, 0.95, (0.8, 0.8)),
    ]
    selected = scheduler.select(candidates, budget=2)
    ids = {item.experiment_id for item in selected}
    assert "novel" in ids
    assert "risky" not in ids
    assert archive.diversity_coverage() > 0
