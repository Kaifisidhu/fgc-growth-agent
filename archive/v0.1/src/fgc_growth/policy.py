"""Immutable capability policy for the networked growth agent.

The model may learn content and tune bounded numerical policies, but it may not
increase its own authority. Capabilities are changed only by editing the policy
outside the agent and restarting it.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import FrozenSet
import hashlib
import ipaddress
import json


@dataclass(frozen=True)
class CapabilityPolicy:
    network_enabled: bool = True
    allowed_domains: FrozenSet[str] = field(default_factory=lambda: frozenset({
        "export.arxiv.org",
        "arxiv.org",
        "api.crossref.org",
    }))
    allowed_schemes: FrozenSet[str] = field(default_factory=lambda: frozenset({"https"}))
    allowed_methods: FrozenSet[str] = field(default_factory=lambda: frozenset({"GET"}))
    max_response_bytes: int = 2_000_000
    timeout_seconds: float = 12.0
    max_requests_per_cycle: int = 12
    max_redirects: int = 0
    user_agent: str = "FGC-Growth-Agent/0.1 (research prototype; read-only)"
    mutable_relative_paths: FrozenSet[str] = field(default_factory=lambda: frozenset({
        "workspace/candidate_genome.json",
        "workspace/memory/evidence.sqlite3",
        "workspace/proposals",
        "results",
    }))
    forbidden_candidate_imports: FrozenSet[str] = field(default_factory=lambda: frozenset({
        "os", "subprocess", "socket", "shutil", "ctypes", "multiprocessing",
        "resource", "signal", "sys", "pathlib", "urllib", "http", "requests",
        "aiohttp", "paramiko", "ftplib", "telnetlib", "pickle", "marshal",
    }))
    allow_automatic_parameter_commit: bool = True
    allow_automatic_code_commit: bool = False
    require_human_approval_for_code: bool = True
    benchmark_time_limit_seconds: int = 30
    max_candidate_source_bytes: int = 50_000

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
            raise PermissionError("path escapes workspace root")
        rel = str(target.relative_to(root_resolved))
        if not any(rel == allowed or rel.startswith(allowed + "/") for allowed in self.mutable_relative_paths):
            raise PermissionError(f"path is outside mutable policy: {rel}")
