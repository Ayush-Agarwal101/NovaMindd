"""Explicitly opted-in, bounded local capture of intermediate execution content."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_CAPTURE_BYTES = 2 * 1024 * 1024
MAX_CAPTURE_EVENTS = 128
MAX_CAPTURE_VALUE_BYTES = 64 * 1024
MAX_CAPTURES_PER_PRINCIPAL = 100
MAX_PRINCIPAL_CAPTURE_BYTES = 32 * 1024 * 1024
MAX_SANITIZE_DEPTH = 16
CAPTURE_RETENTION_HOURS = 24
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_SECRET = re.compile(
    r"(?i)((?:authorization|api[_-]?key|(?:access|refresh|auth|session)?[_-]?token|"
    r"private[_-]?key|password|secret|credential|cookie)"
    r"\s*[\"']?\s*[:=]\s*[\"']?(?:bearer\s+)?|bearer\s+)([^\s,;\"'}]+)"
)
_SECRET_KEY = re.compile(
    r"(?i)(authorization|api[_-]?key|access[_-]?token|refresh[_-]?token|"
    r"auth[_-]?token|session[_-]?token|private[_-]?key|password|secret|credential|cookie)"
)


class CapturedEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: datetime
    stage: str = Field(pattern=r"^[a-z][a-z0-9_.:-]{0,63}$")
    kind: Literal[
        "prompt_template", "assembled_prompt", "raw_response", "parsed_result",
        "validated_output", "intermediate_input", "intermediate_output", "error",
    ]
    value: object


class ExecutionCapture(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    execution_id: str
    created_at: datetime
    expires_at: datetime
    events: list[CapturedEvent] = Field(max_length=MAX_CAPTURE_EVENTS)


class ExecutionCaptureStore:
    """Per-principal content capture, separate from diagnostics and security audit."""

    def __init__(
        self,
        root: Path,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.root = root
        self.clock = clock
        self._lock = threading.RLock()

    def append(
        self, principal_id: str, execution_id: str, stage: str, kind: str, value: object,
        *, retention_hours: Literal[24, 168] = CAPTURE_RETENTION_HOURS,
    ) -> None:
        if not principal_id or not _UUID_RE.fullmatch(execution_id):
            return
        with self._lock:
            try:
                now = self.clock().astimezone(UTC)
                directory = self._directory(principal_id, create=True)
                path = directory / f"{execution_id}.json"
                current = self._read(path)
                self._purge_expired(directory, now)
                if current is None or current.expires_at <= now:
                    current = ExecutionCapture(
                        execution_id=execution_id,
                        created_at=now,
                        expires_at=now + timedelta(hours=retention_hours),
                        events=[],
                    )
                if len(current.events) >= MAX_CAPTURE_EVENTS:
                    return
                event = CapturedEvent(
                    timestamp=now,
                    stage=stage,
                    kind=kind,  # type: ignore[arg-type]
                    value=_sanitize(value),
                )
                updated = current.model_copy(update={"events": [*current.events, event]})
                payload = updated.model_dump_json().encode("utf-8")
                if len(payload) > MAX_CAPTURE_BYTES:
                    return
                self._enforce_principal_quota(directory, path, len(payload))
                self._write(path, payload)
            except Exception:
                # Observability must never interrupt the user's inference.
                return

    def get(self, principal_id: str, execution_id: str) -> ExecutionCapture | None:
        if not principal_id or not _UUID_RE.fullmatch(execution_id):
            return None
        with self._lock:
            now = self.clock().astimezone(UTC)
            directory = self._directory(principal_id, create=False)
            if directory.is_symlink() or not directory.exists():
                return None
            self._purge_expired(directory, now)
            path = directory / f"{execution_id}.json"
            capture = self._read(path)
            if capture is None:
                return None
            if capture.expires_at <= now:
                path.unlink(missing_ok=True)
                return None
            return capture

    def has_capture(self, principal_id: str, execution_id: str) -> bool:
        return self.get(principal_id, execution_id) is not None

    def clear(self, principal_id: str) -> int:
        if not principal_id:
            return 0
        with self._lock:
            directory = self._directory(principal_id, create=False)
            if directory.is_symlink() or not directory.exists():
                return 0
            self._purge_expired(directory, self.clock().astimezone(UTC))
            count = 0
            for path in directory.glob("*.json"):
                try:
                    metadata = path.lstat()
                except FileNotFoundError:
                    continue
                if (
                    stat.S_ISLNK(metadata.st_mode)
                    or not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_uid != os.geteuid()
                ):
                    continue
                path.unlink(missing_ok=True)
                count += 1
            return count

    def _purge_expired(self, directory: Path, now: datetime) -> None:
        if directory.is_symlink() or not directory.exists():
            return
        for path in directory.glob("*.json"):
            try:
                if path.is_symlink():
                    continue
                item = self._read(path)
                if item is None or item.expires_at <= now:
                    path.unlink(missing_ok=True)
            except Exception:
                continue

    def _enforce_principal_quota(
        self, directory: Path, current_path: Path, incoming_bytes: int
    ) -> None:
        """Evict oldest sibling captures if per-principal count or byte limits would be exceeded."""
        entries: list[tuple[float, int, Path]] = []
        total_bytes = 0
        for candidate in directory.glob("*.json"):
            try:
                metadata = candidate.lstat()
            except FileNotFoundError:
                continue
            if (
                stat.S_ISLNK(metadata.st_mode)
                or not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
            ):
                continue
            if candidate == current_path:
                continue
            total_bytes += metadata.st_size
            entries.append((metadata.st_mtime, metadata.st_size, candidate))
        entries.sort(key=lambda item: item[0])
        count_with_current = len(entries) + 1
        while entries and (
            count_with_current > MAX_CAPTURES_PER_PRINCIPAL
            or total_bytes + incoming_bytes > MAX_PRINCIPAL_CAPTURE_BYTES
        ):
            _, size, oldest = entries.pop(0)
            oldest.unlink(missing_ok=True)
            total_bytes -= size
            count_with_current -= 1

    def _path(self, principal_id: str, execution_id: str) -> Path:
        return self._directory(principal_id, create=True) / f"{execution_id}.json"

    def _directory(self, principal_id: str, *, create: bool) -> Path:
        owner = hashlib.sha256(principal_id.encode("utf-8")).hexdigest()
        if create:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.root.is_symlink() or self.root.exists():
            root_metadata = self.root.lstat()
            if (
                stat.S_ISLNK(root_metadata.st_mode)
                or not stat.S_ISDIR(root_metadata.st_mode)
                or root_metadata.st_uid != os.geteuid()
                or root_metadata.st_mode & 0o077
            ):
                raise OSError("unsafe capture root")
        path = self.root / owner
        if create:
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if path.is_symlink() or path.exists():
            metadata = path.lstat()
            if (
                stat.S_ISLNK(metadata.st_mode)
                or not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or metadata.st_mode & 0o077
            ):
                raise OSError("unsafe capture directory")
        return path

    @staticmethod
    def _read(path: Path) -> ExecutionCapture | None:
        try:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            return None
        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or metadata.st_mode & 0o077
                or metadata.st_size > MAX_CAPTURE_BYTES
            ):
                raise OSError("unsafe or oversized capture")
            payload = os.read(descriptor, MAX_CAPTURE_BYTES + 1)
        finally:
            os.close(descriptor)
        if len(payload) > MAX_CAPTURE_BYTES:
            raise OSError("unsafe or oversized capture")
        return ExecutionCapture.model_validate_json(payload)

    @staticmethod
    def _write(path: Path, payload: bytes) -> None:
        descriptor, temporary = tempfile.mkstemp(prefix=".capture-", dir=path.parent)
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def _sanitize(value: object, *, _depth: int = 0) -> object:
    if _depth >= MAX_SANITIZE_DEPTH:
        return "[truncated_depth]"
    if isinstance(value, str):
        text = _SECRET.sub(r"\1[redacted]", value)
        encoded = text.encode("utf-8")
        if len(encoded) > MAX_CAPTURE_VALUE_BYTES:
            text = encoded[:MAX_CAPTURE_VALUE_BYTES].decode("utf-8", errors="ignore")
        return text
    if isinstance(value, dict):
        return {
            str(key)[:128]: (
                "[redacted]"
                if _SECRET_KEY.search(str(key))
                else _sanitize(item, _depth=_depth + 1)
            )
            for key, item in list(value.items())[:128]
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, _depth=_depth + 1) for item in value[:128]]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _sanitize(str(value), _depth=_depth + 1)
