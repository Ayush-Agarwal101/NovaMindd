"""Bounded local audit event records and a private JSONL sink.

The sink is an operational local record, not tamper-evident storage. It is
designed for the single-process local MVP and fails closed for permitted work.
"""

from __future__ import annotations

import os
import re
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

    def __init__(self, path: Path, max_bytes: int = 32 * 1024 * 1024) -> None:
        if max_bytes < 4096:
            raise ValueError("Audit log limit must be at least 4096 bytes")
        self.path = path
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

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
                try:
                    os.fchmod(descriptor, 0o600)
                    current_size = os.fstat(descriptor).st_size
                    if current_size + len(payload) > self.max_bytes:
                        raise AuditUnavailable("audit_log_limit_reached")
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
