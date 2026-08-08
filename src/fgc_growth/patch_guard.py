"""Static guard for human-reviewed candidate source proposals."""
from __future__ import annotations
import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path

from .policy import CapabilityPolicy


@dataclass(frozen=True)
class GuardReport:
    allowed: bool
    findings: tuple[str, ...]
    sha256: str


def inspect_candidate_source(source: str, policy: CapabilityPolicy) -> GuardReport:
    findings: list[str] = []
    encoded = source.encode("utf-8")
    if len(encoded) > policy.max_candidate_source_bytes:
        findings.append("candidate exceeds source size limit")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return GuardReport(False, (f"syntax error: {exc}",), hashlib.sha256(encoded).hexdigest())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name.split(".")[0] for a in node.names]
            for name in names:
                if name in policy.forbidden_candidate_imports:
                    findings.append(f"forbidden import: {name}")
        elif isinstance(node, ast.ImportFrom):
            name = (node.module or "").split(".")[0]
            if name in policy.forbidden_candidate_imports:
                findings.append(f"forbidden import: {name}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec", "compile", "open", "__import__"}:
                findings.append(f"forbidden call: {node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            findings.append(f"dunder attribute access: {node.attr}")
    return GuardReport(not findings, tuple(sorted(set(findings))), hashlib.sha256(encoded).hexdigest())


def write_review_proposal(root: Path, name: str, source: str, policy: CapabilityPolicy) -> Path:
    report = inspect_candidate_source(source, policy)
    proposal_dir = root / "workspace" / "proposals"
    policy.assert_workspace_path(root, proposal_dir)
    proposal_dir.mkdir(parents=True, exist_ok=True)
    path = proposal_dir / f"{name}-{report.sha256[:12]}.py.proposal"
    header = (
        f"# HUMAN REVIEW REQUIRED\n# allowed_by_static_guard={report.allowed}\n"
        f"# findings={list(report.findings)}\n# sha256={report.sha256}\n\n"
    )
    path.write_text(header + source)
    return path
