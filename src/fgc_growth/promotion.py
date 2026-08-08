"""Promotion gates for sandbox-generated code.

Automatic promotion means advancement to an isolated `candidate` branch in the
code laboratory. It never means merging into the package's stable source tree.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

from .policy import CapabilityPolicy
from .patch_guard import inspect_candidate_source


@dataclass(frozen=True)
class PromotionReport:
    auto_promotable: bool
    changed_files: tuple[str, ...]
    findings: tuple[str, ...]
    diff_bytes: int


def _git(worktree: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=worktree, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "git command failed")
    return result.stdout


def inspect_worktree(worktree: Path, base_ref: str, policy: CapabilityPolicy) -> PromotionReport:
    names = _git(worktree, "diff", "--name-only", f"{base_ref}...HEAD").splitlines()
    # Include uncommitted files as well.
    names += _git(worktree, "diff", "--name-only").splitlines()
    names += _git(worktree, "ls-files", "--others", "--exclude-standard").splitlines()
    changed = tuple(sorted(set(x.strip() for x in names if x.strip())))
    findings: list[str] = []
    if not changed:
        findings.append("no code changes")
    if len(changed) > policy.max_files_changed_per_experiment:
        findings.append("too many files changed")

    diff = _git(worktree, "diff", "--binary", base_ref)
    diff_bytes = len(diff.encode("utf-8", errors="replace"))
    # Add untracked contents to the size budget.
    for rel in changed:
        path = worktree / rel
        if path.exists() and path.is_file() and rel not in _git(worktree, "diff", "--name-only", base_ref).splitlines():
            diff_bytes += path.stat().st_size
    if diff_bytes > policy.max_candidate_diff_bytes:
        findings.append("candidate diff exceeds byte limit")

    for rel in changed:
        path = worktree / rel
        if not policy.is_auto_promotable_path(rel):
            findings.append(f"manual review path: {rel}")
        if path.is_symlink():
            findings.append(f"symlink not allowed: {rel}")
        if ".." in Path(rel).parts:
            findings.append(f"path traversal: {rel}")
        if path.is_file() and path.suffix == ".py":
            try:
                source = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError) as exc:
                findings.append(f"unreadable Python source: {rel}: {exc}")
            else:
                guard = inspect_candidate_source(source, policy)
                findings.extend(f"static guard {rel}: {item}" for item in guard.findings)

    return PromotionReport(
        auto_promotable=not findings,
        changed_files=changed,
        findings=tuple(sorted(set(findings))),
        diff_bytes=diff_bytes,
    )
