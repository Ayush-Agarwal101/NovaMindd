"""Bubblewrap runner for server-registered, bounded local operations.

Profiles and worker programs are trusted application configuration. Callers can
select only an operation ID and provide bounded JSON input; they cannot choose a
command, host path, mount, environment variable, or network rule.
"""

from __future__ import annotations

import asyncio
import os
import signal
from dataclasses import dataclass
from pathlib import Path


class SandboxError(Exception):
    """A restricted operation failed or violated a configured bound."""

    def __init__(self, code: str, diagnostic: str | None = None) -> None:
        self.code = code
        self.diagnostic = diagnostic
        super().__init__(code)


class SandboxUnavailable(SandboxError):
    """Required namespace or sandbox enforcement was unavailable."""


@dataclass(frozen=True, slots=True)
class OperationProfile:
    operation_id: str
    worker_script: Path
    mounts: tuple[tuple[Path, str], ...] = ()
    max_input_bytes: int = 25 * 1024 * 1024
    max_output_bytes: int = 8 * 1024 * 1024
    timeout_seconds: float = 45.0
    cpu_seconds: int = 30
    memory_bytes: int = 256 * 1024 * 1024
    process_limit: int = 8
    tmpfs_bytes: int = 16 * 1024 * 1024

    def __post_init__(self) -> None:
        if not self.operation_id or any(
            char not in "abcdefghijklmnopqrstuvwxyz0123456789._-" for char in self.operation_id
        ):
            raise ValueError("Invalid registered operation ID")
        if not self.worker_script.is_absolute() or self.worker_script.is_symlink():
            raise ValueError("Worker script must be a real absolute path")
        if not 1 <= self.max_input_bytes <= 25 * 1024 * 1024:
            raise ValueError("Operation input bound must be between 1 byte and 25 MiB")
        if not 1024 <= self.max_output_bytes <= 8 * 1024 * 1024:
            raise ValueError("Operation output bound must be between 1 KiB and 8 MiB")
        if not 1 <= self.timeout_seconds <= 60 or not 1 <= self.cpu_seconds <= 60:
            raise ValueError("Operation time bounds are outside the allowed range")
        if not 64 * 1024 * 1024 <= self.memory_bytes <= 2 * 1024 * 1024 * 1024:
            raise ValueError("Operation memory bound is outside the allowed range")
        if not 1 <= self.process_limit <= 128:
            raise ValueError("Operation process bound is outside the allowed range")
        if self.memory_bytes * self.process_limit > 4 * 1024 * 1024 * 1024:
            raise ValueError("Combined per-process address-space bounds may not exceed 4 GiB")
        if not 1024 * 1024 <= self.tmpfs_bytes <= 64 * 1024 * 1024:
            raise ValueError("Operation temporary filesystem bound is outside the allowed range")
        for source, destination in self.mounts:
            if not source.is_absolute() or source.is_symlink():
                raise ValueError("Sandbox mount sources must be real absolute paths")
            if not destination.startswith("/opt/") or ".." in Path(destination).parts:
                raise ValueError("Sandbox mount destinations must be fixed paths under /opt")


class BubblewrapRunner:
    """Run only fixed profiles with no host home, credentials, or network namespace."""

    def __init__(
        self,
        profiles: tuple[OperationProfile, ...],
        *,
        bubblewrap: Path = Path("/usr/bin/bwrap"),
        prlimit: Path = Path("/usr/bin/prlimit"),
        python: Path = Path("/usr/bin/python3"),
        authentication_key: bytes | None = None,
    ) -> None:
        if len({profile.operation_id for profile in profiles}) != len(profiles):
            raise ValueError("Registered operation IDs must be unique")
        self.profiles = {profile.operation_id: profile for profile in profiles}
        self.bubblewrap = bubblewrap
        self.prlimit = prlimit
        self.python = python
        if authentication_key is not None and len(authentication_key) < 32:
            raise ValueError("Runner authentication key must contain at least 32 bytes")
        self._authentication_key = authentication_key

    async def run(self, operation_id: str, payload: bytes) -> bytes:
        profile = self.profiles.get(operation_id)
        if profile is None:
            raise SandboxError("operation_not_registered")
        if len(payload) > profile.max_input_bytes:
            raise SandboxError("operation_input_limit_exceeded")
        if not profile.worker_script.is_file() or any(
            not source.exists() for source, _ in profile.mounts
        ):
            raise SandboxUnavailable("registered_operation_files_missing")
        if not all(path.is_file() for path in (self.bubblewrap, self.prlimit, self.python)):
            raise SandboxUnavailable("sandbox_runtime_unavailable")

        key_fd: int | None = None
        if self._authentication_key is not None:
            if not hasattr(os, "memfd_create"):
                raise SandboxUnavailable("runner_key_channel_unavailable")
            try:
                key_fd = os.memfd_create("sovereign-runner-key", 0)
                os.write(key_fd, self._authentication_key)
                os.lseek(key_fd, 0, os.SEEK_SET)
            except OSError as exc:
                if key_fd is not None:
                    os.close(key_fd)
                raise SandboxUnavailable("runner_key_channel_unavailable") from exc
        command = self._command(profile, key_fd)
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                env={},
                pass_fds=(() if key_fd is None else (key_fd,)),
            )
        except OSError as exc:
            raise SandboxUnavailable("sandbox_start_failed") from exc
        finally:
            if key_fd is not None:
                os.close(key_fd)

        async def write_input() -> None:
            assert process.stdin is not None
            try:
                process.stdin.write(payload)
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                process.stdin.close()

        async def read_bounded(stream: asyncio.StreamReader, limit: int, name: str) -> bytes:
            chunks: list[bytes] = []
            total = 0
            while chunk := await stream.read(64 * 1024):
                total += len(chunk)
                if total > limit:
                    raise SandboxError(f"operation_{name}_limit_exceeded")
                chunks.append(chunk)
            return b"".join(chunks)

        assert process.stdout is not None and process.stderr is not None
        tasks = (
            asyncio.create_task(write_input()),
            asyncio.create_task(read_bounded(process.stdout, profile.max_output_bytes, "output")),
            asyncio.create_task(read_bounded(process.stderr, 64 * 1024, "stderr")),
            asyncio.create_task(process.wait()),
        )
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=profile.timeout_seconds)
            output = tasks[1].result()
            tasks[2].result()
        except TimeoutError as exc:
            await self._terminate(process)
            raise SandboxError("operation_timeout") from exc
        except asyncio.CancelledError:
            await self._terminate(process)
            raise
        except SandboxError:
            await self._terminate(process)
            raise
        except Exception as exc:
            await self._terminate(process)
            raise SandboxError("operation_io_failed") from exc
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
        if process.returncode != 0:
            code = (
                "sandbox_enforcement_failed"
                if process.returncode == 125
                else f"operation_exit_{process.returncode}"
            )
            diagnostic = tasks[2].result()[:512].decode("utf-8", errors="replace")
            raise SandboxError(code, diagnostic)
        return output

    def _command(self, profile: OperationProfile, key_fd: int | None = None) -> list[str]:
        sandbox = [
            str(self.bubblewrap),
            "--unshare-all",
            "--unshare-user",
            "--unshare-pid",
            "--unshare-net",
            "--unshare-ipc",
            "--unshare-uts",
            "--disable-userns",
            "--assert-userns-disabled",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
            "--ro-bind",
            "/lib64",
            "/lib64",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--size",
            str(profile.tmpfs_bytes),
            "--tmpfs",
            "/tmp",
            "--dir",
            "/opt",
            "--ro-bind",
            str(profile.worker_script),
            "/opt/worker.py",
        ]
        if key_fd is not None:
            sandbox.extend(("--dir", "/run", "--ro-bind-data", str(key_fd), "/run/runner-key"))
        for source, destination in profile.mounts:
            sandbox.extend(("--ro-bind", str(source), destination))
        sandbox.extend(
            (
                "--chdir",
                "/tmp",
                "--clearenv",
                "--setenv",
                "HOME",
                "/tmp",
                "--setenv",
                "PATH",
                "/usr/bin",
                "--setenv",
                "PYTHONPATH",
                "/opt",
                "--setenv",
                "PYTHONDONTWRITEBYTECODE",
                "1",
                "--",
                str(self.prlimit),
                f"--cpu={profile.cpu_seconds}:{min(60, profile.cpu_seconds + 1)}",
                f"--as={profile.memory_bytes}:{profile.memory_bytes}",
                f"--nproc={profile.process_limit}:{profile.process_limit}",
                f"--fsize={profile.max_output_bytes}:{profile.max_output_bytes}",
                "--nofile=64:64",
                "--",
                str(self.python),
                "/opt/worker.py",
            )
        )
        return sandbox

    @staticmethod
    async def _terminate(process: asyncio.subprocess.Process) -> None:
        if process.returncode is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), timeout=2)
        except TimeoutError:
            process.kill()
            await process.wait()
