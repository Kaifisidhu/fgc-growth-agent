"""Git-worktree laboratory for autonomous candidate-code experiments."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json
import os
import shutil
import subprocess
import time
import uuid

from .policy import CapabilityPolicy
from .promotion import inspect_worktree
from .sandbox import SandboxRunner, SandboxResult
from .canary import CanaryGate


@dataclass(frozen=True)
class CodeProposal:
    name: str
    rationale: str
    files: dict[str, str]
    commands: tuple[str, ...] = (
        "python -m pytest -q",
    )
    promotion_metric: str | None = None
    minimum_metric: float | None = None
    minimum_improvement: float = 0.0

    @classmethod
    def from_json(cls, path: Path) -> "CodeProposal":
        payload = json.loads(path.read_text())
        return cls(
            name=str(payload["name"]),
            rationale=str(payload.get("rationale", "")),
            files={str(k): str(v) for k, v in payload.get("files", {}).items()},
            commands=tuple(str(x) for x in payload.get("commands", ["python -m pytest -q"])),
            promotion_metric=(str(payload["promotion_metric"]) if payload.get("promotion_metric") else None),
            minimum_metric=(float(payload["minimum_metric"]) if payload.get("minimum_metric") is not None else None),
            minimum_improvement=float(payload.get("minimum_improvement", 0.0)),
        )


@dataclass(frozen=True)
class ExperimentResult:
    experiment_id: str
    branch: str
    backend: str
    commands: tuple[dict[str, Any], ...]
    tests_passed: bool
    auto_promoted: bool
    candidate_ref: str | None
    findings: tuple[str, ...]
    changed_files: tuple[str, ...]
    duration_seconds: float
    result_path: str


class CodeLab:
    def __init__(
        self,
        project_root: Path,
        policy: CapabilityPolicy,
        backend: str = "auto",
        allow_local_test_backend: bool = False,
    ) -> None:
        self.project_root = project_root.resolve()
        self.policy = policy
        self.lab_root = self.project_root / "workspace" / "code_lab"
        self.repo = self.lab_root / "repo"
        self.worktrees = self.lab_root / "worktrees"
        self.records = self.lab_root / "records"
        self.metric_registry = self.lab_root / "best_metrics.json"
        self.runner = SandboxRunner(policy, backend, allow_local_test_backend)

    def _git(self, cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            ["git", *args], cwd=cwd, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        if check and result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or f"git {' '.join(args)} failed")
        return result

    def initialize(self, reset: bool = False) -> dict[str, Any]:
        self.policy.assert_workspace_path(self.project_root, self.lab_root)
        if reset and self.lab_root.exists():
            shutil.rmtree(self.lab_root)
        if (self.repo / ".git").exists():
            return self.status()
        self.repo.mkdir(parents=True, exist_ok=True)
        self.worktrees.mkdir(parents=True, exist_ok=True)
        self.records.mkdir(parents=True, exist_ok=True)

        for name in ("src", "tests", "benchmarks"):
            source = self.project_root / name
            if source.exists():
                shutil.copytree(source, self.repo / name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            source = self.project_root / name
            if source.exists():
                shutil.copy2(source, self.repo / name)
        (self.repo / ".gitignore").write_text(
            ".pytest_cache/\n__pycache__/\n*.pyc\n.sandbox_home/\nresults/*.tmp\n"
        )
        self._git(self.repo, "init", "-b", "main")
        self._git(self.repo, "config", "user.name", "FGC Code Lab")
        self._git(self.repo, "config", "user.email", "fgc-lab@localhost")
        self._git(self.repo, "add", ".")
        self._git(self.repo, "commit", "-m", "Immutable v0.5 laboratory baseline")
        self._git(self.repo, "branch", "candidate")
        self._git(self.repo, "branch", "canary")
        return self.status()

    def status(self) -> dict[str, Any]:
        initialized = (self.repo / ".git").exists()
        result: dict[str, Any] = {
            "initialized": initialized,
            "lab_root": str(self.lab_root),
            "backend": self.runner.backend,
            "automatic_candidate_commit": self.policy.allow_automatic_candidate_code_commit,
            "automatic_canary_promotion": self.policy.allow_automatic_canary_promotion,
            "automatic_stable_merge": self.policy.allow_automatic_stable_merge,
        }
        if initialized:
            result["main"] = self._git(self.repo, "rev-parse", "main").stdout.strip()
            result["candidate"] = self._git(self.repo, "rev-parse", "candidate").stdout.strip()
            canary_check = self._git(self.repo, "rev-parse", "canary", check=False)
            if canary_check.returncode != 0:
                self._git(self.repo, "branch", "canary", "main")
            result["canary"] = self._git(self.repo, "rev-parse", "canary").stdout.strip()
            result["candidate_ahead"] = int(
                self._git(self.repo, "rev-list", "--count", "main..candidate").stdout.strip() or "0"
            )
            result["canary_ahead"] = int(
                self._git(self.repo, "rev-list", "--count", "main..canary").stdout.strip() or "0"
            )
        return result

    def promote_candidate_to_canary(
        self,
        paired_gains,
        *,
        seed: int = 20260711,
        minimum_lower_bound: float = 0.005,
        worst_decile_tolerance: float = -0.003,
    ) -> dict[str, Any]:
        """Promote candidate to canary only after paired multi-seed validation."""
        self.initialize()
        gate = CanaryGate(minimum_lower_bound, worst_decile_tolerance)
        decision = gate.evaluate(paired_gains, seed=seed)
        promoted = False
        candidate_ref = self._git(self.repo, "rev-parse", "candidate").stdout.strip()
        before = self._git(self.repo, "rev-parse", "canary").stdout.strip()
        if decision.accepted and self.policy.allow_automatic_canary_promotion:
            self._git(self.repo, "branch", "-f", "canary", candidate_ref)
            promoted = True
        payload = {
            "promoted": promoted,
            "candidate_ref": candidate_ref,
            "canary_before": before,
            "canary_after": self._git(self.repo, "rev-parse", "canary").stdout.strip(),
            "decision": asdict(decision),
            "authority_digest": self.policy.digest(),
        }
        self.records.mkdir(parents=True, exist_ok=True)
        path = self.records / f"canary-{int(time.time())}-{uuid.uuid4().hex[:8]}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        payload["result_path"] = str(path)
        return payload

    def _safe_write(self, worktree: Path, relative: str, content: str) -> None:
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts:
            raise PermissionError(f"invalid candidate path: {relative}")
        target = (worktree / rel).resolve()
        if worktree.resolve() not in target.parents:
            raise PermissionError("candidate path escapes worktree")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    @staticmethod
    def _extract_json_metric(results: list[SandboxResult], key: str) -> float | None:
        for result in reversed(results):
            text = result.stdout.strip()
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                continue
            value: Any = payload
            try:
                for part in key.split("."):
                    value = value[part]
                return float(value)
            except (KeyError, TypeError, ValueError):
                continue
        return None

    def _load_metrics(self) -> dict[str, float]:
        if not self.metric_registry.exists():
            return {}
        return {str(k): float(v) for k, v in json.loads(self.metric_registry.read_text()).items()}

    def _save_metrics(self, values: dict[str, float]) -> None:
        self.metric_registry.write_text(json.dumps(values, indent=2, sort_keys=True))

    def run_proposal(self, proposal: CodeProposal) -> ExperimentResult:
        self.initialize()
        start = time.monotonic()
        experiment_id = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
        clean_name = "".join(c if c.isalnum() or c in "-_" else "-" for c in proposal.name)[:48]
        branch = f"experiment/{clean_name}-{experiment_id}"
        worktree = self.worktrees / experiment_id
        self._git(self.repo, "worktree", "add", "-b", branch, str(worktree), "candidate")
        command_results: list[SandboxResult] = []
        findings: list[str] = []
        auto_promoted = False
        candidate_ref: str | None = None
        try:
            for rel, content in proposal.files.items():
                self._safe_write(worktree, rel, content)
            # Candidate code may use bash, Python, Git, and local build tools here.
            for command in proposal.commands:
                result = self.runner.run_bash(
                    worktree,
                    command,
                    env={"PYTHONPATH": "src", "FGC_CODE_LAB": "1"},
                )
                command_results.append(result)
                if not result.ok:
                    findings.append(f"command failed: {command}")
                    break

            self._git(worktree, "add", ".")
            if self._git(worktree, "diff", "--cached", "--quiet", check=False).returncode != 0:
                self._git(worktree, "commit", "-m", f"Candidate experiment: {proposal.name}")
            report = inspect_worktree(worktree, "candidate", self.policy)
            findings.extend(report.findings)
            tests_passed = bool(command_results) and all(x.ok for x in command_results)
            observed_metric = None
            incumbent_metric = None
            if proposal.promotion_metric:
                observed_metric = self._extract_json_metric(command_results, proposal.promotion_metric)
                registry = self._load_metrics()
                incumbent_metric = registry.get(proposal.promotion_metric)
                if observed_metric is None:
                    findings.append(f"promotion metric missing: {proposal.promotion_metric}")
                if proposal.minimum_metric is not None and (
                    observed_metric is None or observed_metric < proposal.minimum_metric
                ):
                    findings.append("promotion metric below absolute threshold")
                if incumbent_metric is not None and (
                    observed_metric is None
                    or observed_metric < incumbent_metric + proposal.minimum_improvement
                ):
                    findings.append("promotion metric did not improve incumbent")
            if (
                tests_passed
                and report.auto_promotable
                and not findings
                and self.policy.allow_automatic_candidate_code_commit
            ):
                candidate_ref = self._git(worktree, "rev-parse", "HEAD").stdout.strip()
                # Candidate is deliberately not checked out, so moving the ref is safe.
                self._git(self.repo, "branch", "-f", "candidate", candidate_ref)
                auto_promoted = True
                if proposal.promotion_metric and observed_metric is not None:
                    registry = self._load_metrics()
                    registry[proposal.promotion_metric] = observed_metric
                    self._save_metrics(registry)
            result_payload = {
                "experiment_id": experiment_id,
                "proposal": asdict(proposal),
                "branch": branch,
                "backend": self.runner.backend,
                "commands": [asdict(x) for x in command_results],
                "tests_passed": tests_passed,
                "auto_promoted": auto_promoted,
                "candidate_ref": candidate_ref,
                "findings": sorted(set(findings)),
                "changed_files": list(report.changed_files),
                "diff_bytes": report.diff_bytes,
                "promotion_metric": proposal.promotion_metric,
                "observed_metric": observed_metric,
                "incumbent_metric": incumbent_metric,
                "duration_seconds": time.monotonic() - start,
                "authority_digest": self.policy.digest(),
            }
            self.records.mkdir(parents=True, exist_ok=True)
            result_path = self.records / f"{experiment_id}.json"
            result_path.write_text(json.dumps(result_payload, indent=2, sort_keys=True))
            return ExperimentResult(
                experiment_id=experiment_id,
                branch=branch,
                backend=self.runner.backend,
                commands=tuple(asdict(x) for x in command_results),
                tests_passed=tests_passed,
                auto_promoted=auto_promoted,
                candidate_ref=candidate_ref,
                findings=tuple(sorted(set(findings))),
                changed_files=report.changed_files,
                duration_seconds=result_payload["duration_seconds"],
                result_path=str(result_path),
            )
        finally:
            # Keep committed history, remove the disposable filesystem.
            self._git(self.repo, "worktree", "remove", "--force", str(worktree), check=False)
            if worktree.exists():
                shutil.rmtree(worktree, ignore_errors=True)

    def run_shell(self, script: str, base: str = "candidate") -> SandboxResult:
        """Run an operator-requested shell command in a disposable worktree."""
        self.initialize()
        experiment_id = f"shell-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        branch = f"shell/{experiment_id}"
        worktree = self.worktrees / experiment_id
        self._git(self.repo, "worktree", "add", "-b", branch, str(worktree), base)
        try:
            return self.runner.run_bash(worktree, script, env={"PYTHONPATH": "src", "FGC_CODE_LAB": "1"})
        finally:
            self._git(self.repo, "worktree", "remove", "--force", str(worktree), check=False)
            self._git(self.repo, "branch", "-D", branch, check=False)
            shutil.rmtree(worktree, ignore_errors=True)
