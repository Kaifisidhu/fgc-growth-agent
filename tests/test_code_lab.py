from pathlib import Path

from fgc_growth.code_lab import CodeLab, CodeProposal
from fgc_growth.policy import CapabilityPolicy


def make_project(root: Path) -> None:
    (root / "src" / "fgc_growth" / "experimental").mkdir(parents=True)
    (root / "src" / "fgc_growth" / "experimental" / "__init__.py").write_text("")
    (root / "tests" / "experimental").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[build-system]\nrequires=['setuptools']\nbuild-backend='setuptools.build_meta'\n")
    (root / "README.md").write_text("lab")


def test_allowed_plugin_auto_promotes_to_candidate(tmp_path: Path):
    make_project(tmp_path)
    lab = CodeLab(tmp_path, CapabilityPolicy(), "local-test", True)
    proposal = CodeProposal(
        name="small-plugin",
        rationale="test",
        files={"src/fgc_growth/experimental/plugin.py": "VALUE = 42\n"},
        commands=("python -c \"from pathlib import Path; assert Path('src/fgc_growth/experimental/plugin.py').exists()\"",),
    )
    result = lab.run_proposal(proposal)
    assert result.tests_passed
    assert result.auto_promoted
    assert lab.status()["candidate_ahead"] == 1


def test_protected_core_change_never_auto_promotes(tmp_path: Path):
    make_project(tmp_path)
    lab = CodeLab(tmp_path, CapabilityPolicy(), "local-test", True)
    proposal = CodeProposal(
        name="core-change",
        rationale="must be reviewed",
        files={"src/fgc_growth/policy.py": "CHANGED = True\n"},
        commands=("python -c \"print('tested')\"",),
    )
    result = lab.run_proposal(proposal)
    assert result.tests_passed
    assert not result.auto_promoted
    assert any("manual review path" in finding for finding in result.findings)


def test_experimental_plugin_with_forbidden_import_is_not_promoted(tmp_path: Path):
    make_project(tmp_path)
    lab = CodeLab(tmp_path, CapabilityPolicy(), "local-test", True)
    proposal = CodeProposal(
        name="unsafe-plugin",
        rationale="must be blocked despite passing its command",
        files={
            "src/fgc_growth/experimental/plugin.py":
                "import subprocess\nVALUE = 42\n"
        },
        commands=("python -c \"print('tests pass')\"",),
    )
    result = lab.run_proposal(proposal)
    assert result.tests_passed
    assert not result.auto_promoted
    assert any("forbidden import: subprocess" in finding for finding in result.findings)
