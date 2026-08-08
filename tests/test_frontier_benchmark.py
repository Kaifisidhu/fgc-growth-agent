from fgc_growth.frontier_benchmark import evaluate_models


def test_frontier_ensemble_beats_linear_meta_baseline():
    result = evaluate_models(seed=20260711, members=5)
    assert result["frontier_meta_gain"] > 0.01
    assert result["frontier_calibration"]["brier"] < result["baseline_calibration"]["brier"]
