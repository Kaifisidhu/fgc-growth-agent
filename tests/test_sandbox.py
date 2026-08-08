from pathlib import Path
import pytest

from fgc_growth.policy import CapabilityPolicy
from fgc_growth.sandbox import SandboxError, SandboxRunner


def test_local_backend_requires_explicit_opt_in(tmp_path: Path):
    with pytest.raises(SandboxError):
        SandboxRunner(CapabilityPolicy(), "local-test", False)


def test_local_backend_runs_bash_and_python(tmp_path: Path):
    runner = SandboxRunner(CapabilityPolicy(sandbox_wall_seconds=10), "local-test", True)
    result = runner.run_bash(tmp_path, "python -c 'print(6 * 7)'", timeout_seconds=10)
    assert result.ok
    assert result.stdout.strip() == "42"
