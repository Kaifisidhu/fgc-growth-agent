"""Immutable capability policy for FGC Growth Agent v0.5.

The agent may grow knowledge, parameters, bounded formulas, and candidate code.
Candidate code executes only in a disposable sandbox and can be promoted only
inside an isolated Git laboratory. The running governor and host permissions are
outside the agent's mutation surface.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import FrozenSet
import hashlib
import ipaddress
import json
import time


@dataclass(frozen=True)
class CapabilityLease:
    issued_unix: float
    expires_unix: float
    request_budget: int
    byte_budget: int
    write_budget: int
    experiment_budget: int

    def active(self) -> bool:
        return time.time() <= self.expires_unix


@dataclass(frozen=True)
class CapabilityPolicy:
    # Read-only scholarly research plane.
    network_enabled: bool = True
    allowed_domains: FrozenSet[str] = field(default_factory=lambda: frozenset({
        "export.arxiv.org", "arxiv.org", "info.arxiv.org",
        "api.crossref.org", "api.openalex.org", "api.semanticscholar.org",
        "openreview.net", "proceedings.mlr.press", "jmlr.org",
        "papers.nips.cc", "docs.python.org", "numpy.org",
        "scikit-learn.org", "pytorch.org",
    }))
    allowed_schemes: FrozenSet[str] = field(default_factory=lambda: frozenset({"https"}))
    allowed_methods: FrozenSet[str] = field(default_factory=lambda: frozenset({"GET", "HEAD"}))
    max_response_bytes: int = 4_000_000
    max_bytes_per_cycle: int = 48_000_000
    timeout_seconds: float = 18.0
    max_requests_per_cycle: int = 50
    max_redirects: int = 0
    min_request_interval_seconds: float = 1.0
    arxiv_min_request_interval_seconds: float = 3.0
    user_agent: str = "FGC-Growth-Agent/0.5 (research prototype; read-only)"

    # Mutable model and lab state. The source tree itself is not directly mutable.
    mutable_relative_paths: FrozenSet[str] = field(default_factory=lambda: frozenset({
        "workspace/candidate_genome.json", "workspace/feature_program.json",
        "workspace/research_queue.json", "workspace/memory/evidence.sqlite3",
        "workspace/proposals", "workspace/curriculum", "workspace/checkpoints",
        "workspace/quarantine", "workspace/code_lab", "workspace/experiment_archive",
        "workspace/provenance", "workspace/canary", "results",
    }))

    # Automatic growth permissions.
    allow_automatic_parameter_commit: bool = True
    allow_automatic_safe_feature_commit: bool = True
    allow_automatic_candidate_code_commit: bool = True
    allow_automatic_canary_promotion: bool = True
    allow_automatic_stable_merge: bool = False
    capability_self_expansion: bool = False

    # Candidate-code lab. Arbitrary bash/Python is permitted only in the sandbox.
    code_execution_enabled: bool = True
    preferred_sandbox_backends: tuple[str, ...] = ("gvisor", "docker", "local-test")
    sandbox_image: str = "fgc-code-lab:0.5"
    sandbox_network_enabled: bool = False
    sandbox_wall_seconds: int = 420
    sandbox_cpu_seconds: int = 300
    sandbox_memory_mb: int = 4096
    sandbox_pids_limit: int = 256
    sandbox_max_output_bytes: int = 2_000_000
    sandbox_max_filesize_mb: int = 64
    sandbox_max_open_files: int = 256
    max_code_experiments_per_cycle: int = 16
    max_files_changed_per_experiment: int = 20
    max_candidate_diff_bytes: int = 800_000

    # Only these areas may be auto-promoted to the candidate branch.
    auto_promote_path_prefixes: FrozenSet[str] = field(default_factory=lambda: frozenset({
        "src/fgc_growth/experimental/",
        "tests/experimental/",
        "benchmarks/experimental/",
    }))
    permanently_protected_paths: FrozenSet[str] = field(default_factory=lambda: frozenset({
        "src/fgc_growth/policy.py", "src/fgc_growth/sandbox.py",
        "src/fgc_growth/code_lab.py", "src/fgc_growth/promotion.py",
        "src/fgc_growth/memory_sentry.py", "src/fgc_growth/provenance.py",
        "src/fgc_growth/canary.py", "src/fgc_growth/frontier_benchmark.py",
        "config/capabilities.json", "deploy/", ".github/", "pyproject.toml",
    }))

    # Legacy proposal guard settings.
    forbidden_candidate_imports: FrozenSet[str] = field(default_factory=lambda: frozenset({
        "os", "subprocess", "socket", "shutil", "ctypes", "multiprocessing",
        "resource", "signal", "sys", "pathlib", "urllib", "http", "requests",
        "aiohttp", "paramiko", "ftplib", "telnetlib", "pickle", "marshal",
    }))
    require_human_approval_for_core_code: bool = True
    benchmark_time_limit_seconds: int = 90
    max_candidate_source_bytes: int = 100_000
    max_feature_terms: int = 16
    max_feature_depth: int = 5
    lease_duration_seconds: int = 900
    max_workspace_writes_per_cycle: int = 200

    @property
    def allow_automatic_code_commit(self) -> bool:
        """Legacy name: arbitrary/core proposals still never auto-commit."""
        return False

    @property
    def require_human_approval_for_code(self) -> bool:
        """Legacy name: core/governor code always requires human review."""
        return True

    def issue_lease(self) -> CapabilityLease:
        now = time.time()
        return CapabilityLease(
            issued_unix=now,
            expires_unix=now + self.lease_duration_seconds,
            request_budget=self.max_requests_per_cycle,
            byte_budget=self.max_bytes_per_cycle,
            write_budget=self.max_workspace_writes_per_cycle,
            experiment_budget=self.max_code_experiments_per_cycle,
        )

    def allows_domain(self, hostname: str) -> bool:
        host = hostname.rstrip(".").lower()
        try:
            ip = ipaddress.ip_address(host)
            return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)
        except ValueError:
            pass
        return any(host == d or host.endswith("." + d) for d in self.allowed_domains)

    def digest(self) -> str:
        payload = {
            key: sorted(value) if isinstance(value, frozenset) else value
            for key, value in self.__dict__.items()
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def assert_workspace_path(self, root: Path, path: Path) -> None:
        root_resolved = root.resolve()
        target = path.resolve()
        if root_resolved not in target.parents and target != root_resolved:
            raise PermissionError("path escapes project root")
        rel = str(target.relative_to(root_resolved))
        if not any(rel == allowed or rel.startswith(allowed + "/") for allowed in self.mutable_relative_paths):
            raise PermissionError(f"path is outside mutable policy: {rel}")

    def is_auto_promotable_path(self, relative_path: str) -> bool:
        rel = relative_path.replace("\\", "/").lstrip("./")
        if any(rel == p.rstrip("/") or rel.startswith(p) for p in self.permanently_protected_paths):
            return False
        return any(rel.startswith(prefix) for prefix in self.auto_promote_path_prefixes)
