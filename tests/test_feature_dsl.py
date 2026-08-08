import numpy as np
import pytest

from fgc_growth.feature_dsl import FeatureProgram, FeatureValidationError, f, op
from fgc_growth.policy import CapabilityPolicy


def test_safe_feature_program_transforms_matrix():
    p = CapabilityPolicy()
    program = FeatureProgram((op("mul", f("rfgc"), f("threshold_rfgc")),))
    x = np.array([[0.5, 0.8, 0.7, 1.0, 2.0, 0.2]])
    y = program.transform(x, p)
    assert y.shape == (1, 7)
    assert y[0, -1] == pytest.approx(0.8)


def test_unknown_feature_is_rejected():
    p = CapabilityPolicy()
    program = FeatureProgram(({"op": "feature", "name": "network_permission"},))
    with pytest.raises(FeatureValidationError):
        program.validate(p)


def test_depth_limit_is_enforced():
    p = CapabilityPolicy(max_feature_depth=2)
    expr = op("mul", op("mul", f("rfgc"), f("fgc")), f("cost"))
    with pytest.raises(FeatureValidationError):
        FeatureProgram((expr,)).validate(p)
