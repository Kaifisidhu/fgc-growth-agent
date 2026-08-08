from fgc_growth.patch_guard import inspect_candidate_source
from fgc_growth.policy import CapabilityPolicy


def test_safe_candidate():
    r = inspect_candidate_source("def score(x):\n    return x * 2\n", CapabilityPolicy())
    assert r.allowed


def test_unsafe_candidate():
    r = inspect_candidate_source("import os\nos.system('echo x')\n", CapabilityPolicy())
    assert not r.allowed
    assert any("forbidden import" in x for x in r.findings)
