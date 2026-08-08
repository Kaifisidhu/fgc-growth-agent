"""Disposable execution backends for candidate code.

Production use should select gVisor or rootless Docker. The local backend exists
only for tests and already-containerized development environments; it is not a
security boundary because a normal subprocess shares the host kernel and file
namespace.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import shlex
import shutil
import subprocess
import time

from .policy import CapabilityPolicy


class SandboxError(RuntimeError):
    pass


@dataclass(frozen=True)
class SandboxResult:
    backend: str
    command: str
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


class SandboxRunner:
    def __init__(
        self,
        policy: CapabilityPolicy,
        backend: str = "auto",
        allow_local_test_backend: bool = False,
    ) -> None:
        self.policy = policy
        self.allow_local_test_backend = allow_local_test_backend
        self.backend = self._resolve_backend(backend)

    @staticmethod
    def available_backends() -> dict[str, bool]:
        return {
            "gvisor": bool(shutil.which("docker") and shutil.which("runsc")),
            "docker": bool(shutil.which("docker")),
            "local-test": True,
        }

    def _resolve_backend(self, requested: str) -> str:
        available = self.available_backends()
        if requested != "auto":
            if requested not in available or not available[requested]:
                raise SandboxError(f"sandbox backend unavailable: {requested}")
            if requested == "local-test" and not self.allow_local_test_backend:
                raise SandboxError("local-test is not a security boundary; explicit opt-in required")
            return requested
        for candidate in self.policy.preferred_sandbox_backends:
            if available.get(candidate):
                if candidate == "local-test" and not self.allow_local_test_backend:
                    continue
                return candidate
        raise SandboxError("no secure sandbox backend found; install gVisor or Docker")

    def run_bash(
        self,
        workspace: Path,
        script: str,
        timeout_seconds: int | None = None,
        env: dict[str, str] | None = None,
    ) -> SandboxResult:
        if not self.policy.code_execution_enabled:
            raise SandboxError("code execution is disabled by policy")
        workspace = workspace.resolve()
        if not workspace.is_dir():
            raise SandboxError(f"workspace does not exist: {workspace}")
        timeout = min(timeout_seconds or self.policy.sandbox_wall_seconds, self.policy.sandbox_wall_seconds)
        if self.backend in {"docker", "gvisor"}:
            return self._run_container(workspace, script, timeout, env or {})
        return self._run_local(workspace, script, timeout, env or {})

    def run_argv(
        self,
        workspace: Path,
        argv: Sequence[str],
        timeout_seconds: int | None = None,
        env: dict[str, str] | None = None,
    ) -> SandboxResult:
        return self.run_bash(
            workspace,
            "exec " + " ".join(shlex.quote(str(x)) for x in argv),
            timeout_seconds=timeout_seconds,
            env=env,
        )

    def _run_container(self, workspace: Path, script: str, timeout: int, env: dict[str, str]) -> SandboxResult:
        runtime_args = ["--runtime=runsc"] if self.backend == "gvisor" else []
        network = "bridge" if self.policy.sandbox_network_enabled else "none"
        cmd = [
            "docker", "run", "--rm", *runtime_args,
            "--network", network,
            "--read-only",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges:true",
            "--pids-limit", str(self.policy.sandbox_pids_limit),
            "--memory", f"{self.policy.sandbox_memory_mb}m",
            "--cpus", "1.0",
            "--user", "65532:65532",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=256m",
            "--mount", f"type=bind,src={workspace},dst=/workspace,rw",
            "--workdir", "/workspace",
            "-e", "HOME=/tmp/home",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "PYTHONUNBUFFERED=1",
        ]
        for key, value in sorted(env.items()):
            if not key.replace("_", "").isalnum():
                raise SandboxError(f"invalid environment name: {key}")
            cmd += ["-e", f"{key}={value}"]
        cmd += [self.policy.sandbox_image, "bash", "-lc", script]
        return self._subprocess(cmd, timeout, backend=self.backend, command=script)

    def _run_local(self, workspace: Path, script: str, timeout: int, env: dict[str, str]) -> SandboxResult:
        if not self.allow_local_test_backend:
            raise SandboxError("local-test backend requires explicit opt-in")
        clean_env = {
            "PATH": "/opt/pyvenv/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(workspace / ".sandbox_home"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "NO_PROXY": "*",
            "no_proxy": "*",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        clean_env.update(env)
        (workspace / ".sandbox_home").mkdir(exist_ok=True)
        memory = self.policy.sandbox_memory_mb * 1024 * 1024
        filesize = self.policy.sandbox_max_filesize_mb * 1024 * 1024
        # Avoid Python preexec_fn: it can deadlock in processes that loaded
        # threaded numerical libraries. prlimit applies kernel limits safely.
        cmd = [
            "prlimit",
            f"--cpu={self.policy.sandbox_cpu_seconds}",
            f"--as={memory}",
            f"--fsize={filesize}",
            f"--nofile={self.policy.sandbox_max_open_files}",
            "--", "bash", "--noprofile", "--norc", "-lc", script,
        ]
        return self._subprocess(
            cmd, timeout, backend="local-test", command=script,
            cwd=workspace, env=clean_env,
        )

    def _subprocess(
        self,
        cmd: list[str],
        timeout: int,
        backend: str,
        command: str,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        preexec_fn=None,
    ) -> SandboxResult:
        start = time.monotonic()
        try:
            completed = subprocess.run(
                cmd,
                cwd=str(cwd) if cwd else None,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                preexec_fn=preexec_fn,
                check=False,
            )
            stdout = completed.stdout[: self.policy.sandbox_max_output_bytes]
            stderr = completed.stderr[: self.policy.sandbox_max_output_bytes]
            return SandboxResult(
                backend=backend, command=command, returncode=completed.returncode,
                stdout=stdout, stderr=stderr,
                duration_seconds=time.monotonic() - start,
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxResult(
                backend=backend, command=command, returncode=124,
                stdout=(exc.stdout or "")[: self.policy.sandbox_max_output_bytes] if isinstance(exc.stdout, str) else "",
                stderr=(exc.stderr or "")[: self.policy.sandbox_max_output_bytes] if isinstance(exc.stderr, str) else "",
                duration_seconds=time.monotonic() - start, timed_out=True,
            )
