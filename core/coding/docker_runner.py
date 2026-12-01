"""Rootless-only, local-image Docker execution with a fixed invocation profile."""

from __future__ import annotations

import asyncio
import os
import signal
import stat
import uuid
from pathlib import Path

from core.sandbox.bubblewrap import BubblewrapRunner, SandboxError


class PreferredCodingRunner:
    """Prefer rootless Docker and fall back to the existing isolated Bubblewrap profile."""

    def __init__(
        self,
        fallback: BubblewrapRunner,
        *,
        docker: Path = Path("/usr/bin/docker"),
        image: str = "python:3.12-slim",
        worker: Path,
        timeout_seconds: float = 10,
        output_limit: int = 1024 * 1024,
    ) -> None:
        if not image or any(
            char not in "abcdefghijklmnopqrstuvwxyz0123456789.:/_-" for char in image
        ):
            raise ValueError("Docker image name must be a fixed local image reference")
        if worker.is_symlink() or not worker.is_absolute():
            raise ValueError("Docker worker must be a fixed absolute regular file")
        self.fallback = fallback
        self.docker = docker
        self.image = image
        self.worker = worker
        self.timeout_seconds = timeout_seconds
        self.output_limit = output_limit

    async def run(self, operation_id: str, payload: bytes) -> bytes:
        if operation_id != "coding.python":
            raise SandboxError("operation_not_registered")
        if len(payload) > 25 * 1024 * 1024:
            raise SandboxError("operation_input_limit_exceeded")
        if not self.worker.is_file() or not self.docker.is_file():
            return await self.fallback.run(operation_id, payload)
        if not await self._rootless_daemon() or not await self._local_image():
            return await self.fallback.run(operation_id, payload)
        return await self._run_docker(payload)

    async def _probe(self, *args: str) -> tuple[int, bytes]:
        try:
            process = await asyncio.create_subprocess_exec(
                str(self.docker),
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=self._docker_env(),
            )
            output, _ = await asyncio.wait_for(process.communicate(), timeout=3)
            return process.returncode or 0, output[:4096]
        except (OSError, TimeoutError):
            return 1, b""

    async def _rootless_daemon(self) -> bool:
        socket_path = Path(f"/run/user/{os.getuid()}/docker.sock")
        try:
            socket_stat = socket_path.lstat()
        except OSError:
            return False
        if (
            not stat.S_ISSOCK(socket_stat.st_mode)
            or socket_stat.st_uid != os.getuid()
            or socket_path.is_symlink()
        ):
            return False
        status, output = await self._probe("info", "--format", "{{json .SecurityOptions}}")
        return status == 0 and b"rootless" in output.lower()

    async def _local_image(self) -> bool:
        status, _ = await self._probe("image", "inspect", self.image, "--format", "{{.Id}}")
        return status == 0

    async def _run_docker(self, payload: bytes) -> bytes:
        container = f"sovereign-coding-{uuid.uuid4().hex}"
        command = self._docker_command(container)
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                env=self._docker_env(),
            )
        except OSError as exc:
            raise SandboxError("docker_start_failed") from exc

        async def write_input() -> None:
            assert process.stdin is not None
            process.stdin.write(payload)
            await process.stdin.drain()
            process.stdin.close()

        async def read_bounded(stream: asyncio.StreamReader, limit: int) -> bytes:
            content = bytearray()
            while chunk := await stream.read(16 * 1024):
                if len(content) + len(chunk) > limit:
                    raise SandboxError("operation_output_limit_exceeded")
                content.extend(chunk)
            return bytes(content)

        assert process.stdout is not None and process.stderr is not None
        tasks = (
            asyncio.create_task(write_input()),
            asyncio.create_task(read_bounded(process.stdout, self.output_limit)),
            asyncio.create_task(read_bounded(process.stderr, 4096)),
            asyncio.create_task(process.wait()),
        )
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=self.timeout_seconds)
            stdout = tasks[1].result()
            stderr = tasks[2].result()
        except TimeoutError as exc:
            await self._stop(process, container)
            raise SandboxError("operation_timeout") from exc
        except asyncio.CancelledError:
            await self._stop(process, container)
            raise
        except SandboxError:
            await self._stop(process, container)
            raise
        except Exception as exc:
            await self._stop(process, container)
            raise SandboxError("docker_execution_failed") from exc
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
        if process.returncode != 0:
            diagnostic = stderr[:512].decode("utf-8", errors="replace")
            raise SandboxError("docker_execution_failed", diagnostic)
        return stdout

    def _docker_command(self, container: str) -> list[str]:
        return [
            str(self.docker),
            "run",
            "--pull=never",
            "--rm",
            "--name",
            container,
            "--network",
            "none",
            "--read-only",
            "--user",
            "65534:65534",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--pids-limit",
            "8",
            "--memory",
            "256m",
            "--cpus",
            "0.5",
            "--ulimit",
            "cpu=5:6",
            "--ulimit",
            "fsize=65536:65536",
            "--ulimit",
            "nofile=64:64",
            "--ulimit",
            "core=0:0",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
            "--tmpfs",
            "/workspace:rw,noexec,nosuid,nodev,size=16m,mode=1777",
            "--workdir",
            "/workspace",
            "--mount",
            f"type=bind,src={self.worker},dst=/opt/coding_worker.py,readonly",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            "--env",
            "HOME=/tmp",
            self.image,
            "python",
            "/opt/coding_worker.py",
        ]

    async def _stop(self, process: asyncio.subprocess.Process, container: str) -> None:
        if process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.wait(), timeout=2)
            except TimeoutError:
                process.kill()
                await process.wait()
        await self._probe("rm", "--force", container)

    @staticmethod
    def _docker_env() -> dict[str, str]:
        return {
            "PATH": "/usr/bin:/bin",
            "HOME": "/nonexistent",
            "DOCKER_HOST": f"unix:///run/user/{os.getuid()}/docker.sock",
        }
