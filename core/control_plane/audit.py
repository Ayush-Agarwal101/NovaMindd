"""Bounded local audit event records and a private JSONL sink.

The sink is an operational local record, not tamper-evident storage. It is
designed for the single-process local MVP and fails closed for permitted work.
"""

from __future__ import annotations

import os
import re
import stat
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class AuditUnavailable(Exception):
    """An authorization decision could not be durably recorded."""

    def __init__(self, code: str = "audit_storage_unavailable") -> None:
        self.code = (
            code if re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code) else "audit_storage_unavailable"
        )
        super().__init__(self.code)


class AuditEvent(BaseModel):
    """Metadata-only event; raw arguments, documents, and secrets are excluded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: UUID = Field(default_factory=uuid4)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    request_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")
    principal_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")
    action: str = Field(pattern=r"^[a-z][a-z0-9_.:-]{0,127}$")
    resource_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,256}$")
    argument_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    outcome: str = Field(
        pattern=r"^(allowed|denied|approval_required|approval_granted|indeterminate|completed|failed|validation_failed)$"
    )
    policy_version: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,64}$")
    reason_code: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    diagnostic_category: str | None = Field(
        default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$"
    )
    diagnostic_stage_index: int | None = Field(default=None, ge=0, le=7)
    diagnostic_pipeline: str | None = Field(
        default=None, pattern=r"^(document|vision|reasoning|coding)$"
    )
    diagnostic_exception_type: str | None = Field(
        default=None, pattern=r"^[A-Za-z][A-Za-z0-9]{0,63}$"
    )
    diagnostic_field: str | None = Field(
        default=None, pattern=r"^(stage_id|depends_on|document_ids|image_ids|pipeline)$"
    )
    diagnostic_expected_reference_type: str | None = Field(
        default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$"
    )
    diagnostic_attempt: int | None = Field(default=None, ge=1, le=2)
    inference_started_at: datetime | None = None
    inference_completed_at: datetime | None = None
    inference_duration_ms: int | None = Field(default=None, ge=0, le=600_000)
    model_id: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9._:/-]{1,128}$"
    )
    model_selected: bool | None = None
    model_used: bool | None = None
    resident_before: bool | None = None
    resident_after: bool | None = None
    residency_checked_before_at: datetime | None = None
    residency_checked_after_at: datetime | None = None


class AuditSink(Protocol):
    def append(self, event: AuditEvent) -> None:
        """Durably append one event or raise AuditUnavailable."""


class JsonlAuditSink:
    """Append compact JSONL events under a private directory with a size bound."""

    def __init__(
        self,
        path: Path,
        max_bytes: int = 32 * 1024 * 1024,
        *,
        max_rotated_files: int = 4,
    ) -> None:
        if max_bytes < 4096:
            raise ValueError("Audit log limit must be at least 4096 bytes")
        if max_rotated_files < 0:
            raise ValueError("Rotated audit file count must be non-negative")
        self.path = path
        self.max_bytes = max_bytes
        self.max_rotated_files = max_rotated_files
        self._lock = threading.Lock()

    def _archive_path(self, index: int) -> Path:
        return self.path.with_name(f"{self.path.name}.{index}")

    def _all_files_chronological(self) -> list[Path]:
        files = [self._archive_path(idx) for idx in range(self.max_rotated_files, 0, -1)]
        files.append(self.path)
        return files

    def _validate_archive_target(self, target: Path) -> None:
        if target.is_symlink():
            raise AuditUnavailable("audit_storage_unavailable")
        if target.exists():
            meta = target.lstat()
            if (
                not stat.S_ISREG(meta.st_mode)
                or meta.st_uid != os.geteuid()
                or meta.st_mode & 0o077
            ):
                raise AuditUnavailable("audit_storage_unavailable")

    def _rotate_locked(self) -> None:
        oldest = self._archive_path(self.max_rotated_files)
        self._validate_archive_target(oldest)
        oldest.unlink(missing_ok=True)
        for index in range(self.max_rotated_files - 1, 0, -1):
            source = self._archive_path(index)
            self._validate_archive_target(source)
            if source.exists():
                dest = self._archive_path(index + 1)
                self._validate_archive_target(dest)
                os.replace(source, dest)
        self._validate_archive_target(self.path)
        if self.path.exists():
            os.replace(self.path, self._archive_path(1))

    def _read_bounded_file(self, file_path: Path) -> bytes | None:
        try:
            descriptor = os.open(file_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            return None
        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or metadata.st_mode & 0o077
                or metadata.st_size > self.max_bytes
            ):
                raise AuditUnavailable("audit_storage_unavailable")
            payload = os.read(descriptor, self.max_bytes + 1)
        finally:
            os.close(descriptor)
        if len(payload) > self.max_bytes:
            raise AuditUnavailable("audit_storage_unavailable")
        return payload

    def append(self, event: AuditEvent) -> None:
        payload = event.model_dump_json().encode("utf-8") + b"\n"
        if len(payload) > self.max_bytes:
            raise AuditUnavailable("audit_event_exceeds_limit")

        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                if self.path.parent.is_symlink() or not self.path.parent.is_dir():
                    raise OSError("unsafe audit directory")
                os.chmod(self.path.parent, 0o700)
                flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
                descriptor = os.open(self.path, flags, 0o600)
                rotated = False
                try:
                    os.fchmod(descriptor, 0o600)
                    current_size = os.fstat(descriptor).st_size
                    if current_size + len(payload) > self.max_bytes:
                        if self.max_rotated_files <= 0:
                            raise AuditUnavailable("audit_log_limit_reached")
                        rotated = True
                finally:
                    if rotated:
                        os.close(descriptor)
                if rotated:
                    self._rotate_locked()
                    descriptor = os.open(self.path, flags, 0o600)
                try:
                    os.fchmod(descriptor, 0o600)
                    written = 0
                    while written < len(payload):
                        written += os.write(descriptor, payload[written:])
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            except AuditUnavailable:
                raise
            except (OSError, ValueError, TypeError) as exc:
                raise AuditUnavailable("audit_storage_unavailable") from exc

    def read_events(
        self,
        principal_id: str,
        *,
        limit: int | None = 200,
        include_actions: set[str] | frozenset[str] | None = None,
        exclude_actions: set[str] | frozenset[str] | None = None,
    ) -> list[AuditEvent]:
        """Read a bounded, owner-filterable view; callers must project safe fields."""
        if limit is not None and not 1 <= limit <= 500:
            raise ValueError("Audit history limit is invalid")
        with self._lock:
            parent = self.path.parent
            if parent.is_symlink():
                raise AuditUnavailable("audit_storage_unavailable")
            if parent.exists():
                parent_meta = parent.lstat()
                if (
                    not stat.S_ISDIR(parent_meta.st_mode)
                    or parent_meta.st_uid != os.geteuid()
                    or parent_meta.st_mode & 0o077
                ):
                    raise AuditUnavailable("audit_storage_unavailable")
            events: list[AuditEvent] = []
            for file_path in self._all_files_chronological():
                payload = self._read_bounded_file(file_path)
                if payload is None:
                    continue
                for line in payload.splitlines():
                    try:
                        event = AuditEvent.model_validate_json(line)
                    except Exception:
                        continue
                    if event.principal_id != principal_id:
                        continue
                    if include_actions is not None and event.action not in include_actions:
                        continue
                    if exclude_actions and event.action in exclude_actions:
                        continue
                    events.append(event)
            return events if limit is None else events[-limit:]

    def clear_principal(self, principal_id: str) -> int:
        """Remove all audit events belonging to principal_id, preserving other principals."""
        with self._lock:
            parent = self.path.parent
            if parent.is_symlink():
                raise AuditUnavailable("audit_storage_unavailable")
            if parent.exists():
                parent_meta = parent.lstat()
                if (
                    not stat.S_ISDIR(parent_meta.st_mode)
                    or parent_meta.st_uid != os.geteuid()
                    or parent_meta.st_mode & 0o077
                ):
                    raise AuditUnavailable("audit_storage_unavailable")
            total_removed = 0
            for file_path in self._all_files_chronological():
                payload = self._read_bounded_file(file_path)
                if payload is None:
                    continue
                removed = 0
                retained: list[bytes] = []
                for line in payload.splitlines():
                    if not line:
                        continue
                    try:
                        event = AuditEvent.model_validate_json(line)
                    except Exception:
                        retained.append(line + b"\n")
                        continue
                    if event.principal_id == principal_id:
                        removed += 1
                    else:
                        retained.append(event.model_dump_json().encode("utf-8") + b"\n")
                if removed == 0:
                    continue
                total_removed += removed
                if not retained:
                    file_path.unlink(missing_ok=True)
                    continue

                updated = b"".join(retained)
                fd, temporary = tempfile.mkstemp(prefix=".audit-", dir=parent)
                try:
                    os.fchmod(fd, 0o600)
                    written = 0
                    while written < len(updated):
                        written += os.write(fd, updated[written:])
                    os.fsync(fd)
                    os.close(fd)
                    fd = -1
                    os.replace(temporary, file_path)
                finally:
                    if fd >= 0:
                        os.close(fd)
                    try:
                        os.unlink(temporary)
                    except FileNotFoundError:
                        pass
            return total_removed
