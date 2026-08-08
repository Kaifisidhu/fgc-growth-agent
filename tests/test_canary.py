import numpy as np

from fgc_growth.canary import CanaryGate


def test_canary_accepts_reliable_gain_and_rejects_regression():
    gate = CanaryGate(minimum_lower_bound=0.0, worst_decile_tolerance=-0.002)
    good = gate.evaluate(np.linspace(0.002, 0.01, 40), bootstrap_samples=500)
    bad = gate.evaluate(np.r_[np.full(35, 0.01), np.full(5, -0.05)], bootstrap_samples=500)
    assert good.accepted
    assert not bad.accepted
