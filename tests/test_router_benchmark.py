from fgc_growth.router_benchmark import (
    _dataset,
    _evaluate,
    constant_baseline,
    gate_from_coefficients,
    optimize_coefficients,
)


def test_contextual_router_can_beat_best_constant_gate():
    coefficients, _ = optimize_coefficients(seed=20260711, iterations=200)
    rows = _dataset(20260999, 520, (48, 64, 96, 128, 192, 256))
    _, baseline = constant_baseline(rows)
    candidate = _evaluate(rows, gate_from_coefficients(coefficients))
    assert candidate.score > baseline.score + 0.002
