"""Optional, privacy-filtered pipeline diagnostics, isolated by local principal."""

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

RETENTION_HOURS = (24, 168)
MAX_DIAGNOSTIC_BYTES = 8 * 1024 * 1024
MAX_DIAGNOSTIC_EVENTS = 20_000
REDACTED_REFERENCE = "[redacted]"
MAX_REFERENCE_LENGTH = 128
_IDENTIFIER_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/#-]*$")
_REFERENCE_MARKER = re.compile(
    r"(?:^|[._:/#-])(?:source|src|ref|citation|evidence|doc|image)(?:$|[._:/#-])",
    re.IGNORECASE,
)
_REFERENCE_WRAPPER = re.compile(
    r"^[\s\[({<\"'`]*"
    r"(?P<id>(?:[0-9a-fA-F-]{36}:p[1-9][0-9]*:(?:c|s)(?:0|[1-9][0-9]*)|"
    r"source[-_ ](?:0|[1-9][0-9]*)|image-(?:0|[1-9][0-9]*)))"
    r"(?:\s*(?:\((?:page|p\.?)\s*[:#]?\s*[1-9][0-9]*\)|"
    r"\[(?:page|p\.?)\s*[:#]?\s*[1-9][0-9]*\]))?"
    r"[\s\])}>,.;:#\"'`]*$",
    re.IGNORECASE,
)


class DiagnosticSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    retention_hours: Literal[24, 168] = 24


class DiagnosticEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    occurred_at: datetime
    execution_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")
    stage_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,64}$")
    event_type: Literal[
        "source_reference_validation", "document_answer_validation", "stage_failure",
        "operational_stage",
    ]
    stage_name: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_.:-]{0,63}$")
    duration_ms: int | None = Field(default=None, ge=0, le=86_400_000)
    outcome: Literal["completed", "failed", "skipped"] | None = None
    model_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._:/-]{1,128}$")
    counts: dict[str, int] = Field(default_factory=dict, max_length=12)
    document_citation_ids: list[str] = Field(default_factory=list, max_length=32)
    allowed_source_ids: list[str] = Field(default_factory=list, max_length=32)
    model_returned_source_refs: list[str] = Field(default_factory=list, max_length=32)
    normalized_references: list[str] = Field(default_factory=list, max_length=32)
    validation_outcome: Literal["captured", "passed", "rejected"] | None = None
    rejection_reason: Literal[
        "unknown_or_malformed_reference", "required_reference_missing"
    ] | None = None
    model_output_shape: Literal[
        "not_called", "invalid_json", "invalid_claim_structure", "empty_claims", "claims"
    ] | None = None
    claim_count: int | None = Field(default=None, ge=0, le=12)
    claims_with_text: int | None = Field(default=None, ge=0, le=12)
    failure_code: str | None = Field(
        default=None, pattern=r"^[a-z][a-z0-9_]{0,63}$"
    )


class DiagnosticsManager:
    """Creates owner-scoped stores without retaining principal IDs in diagnostic files."""

    def __init__(
        self,
        root: Path,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.root = root
        self.clock = clock

    def for_principal(self, principal_id: str) -> DiagnosticsStore:
        owner_key = hashlib.sha256(principal_id.encode("utf-8")).hexdigest()
        return DiagnosticsStore(self.root / owner_key, clock=self.clock)


class DiagnosticsStore:
    def __init__(self, directory: Path, *, clock: Callable[[], datetime]) -> None:
        self.directory = directory
        self.clock = clock
        self.settings_path = directory / "settings.json"
        self.events_path = directory / "events.jsonl"
        self._lock = threading.RLock()

    def read_settings(self) -> DiagnosticSettings:
        with self._lock:
            self._ensure_directory(create=False)
            try:
                payload = self._read_private_file(self.settings_path, 4096)
            except FileNotFoundError:
                return DiagnosticSettings()
            return DiagnosticSettings.model_validate_json(payload)

    def write_settings(self, settings: DiagnosticSettings) -> None:
        with self._lock:
            self._ensure_directory(create=True)
            self._atomic_write(self.settings_path, settings.model_dump_json().encode("utf-8"))
            self.prune()

    def record_source_references(
        self,
        *,
        execution_id: str,
        stage_id: str,
        document_citation_ids: list[str],
        allowed_source_ids: list[str],
        model_returned_source_refs: list[str],
        normalized_references: list[str],
        validation_outcome: Literal["captured", "passed", "rejected"],
        rejection_reason: Literal[
            "unknown_or_malformed_reference", "required_reference_missing"
        ]
        | None = None,
    ) -> None:
        """Append one filtered event; every failure is swallowed so execution can continue."""
        try:
            with self._lock:
                if not self.read_settings().enabled:
                    return
                event = DiagnosticEvent(
                    occurred_at=self.clock().astimezone(UTC),
                    execution_id=execution_id,
                    stage_id=stage_id,
                    event_type="source_reference_validation",
                    document_citation_ids=_safe_references(document_citation_ids),
                    allowed_source_ids=_safe_references(allowed_source_ids),
                    model_returned_source_refs=_safe_references(model_returned_source_refs),
                    normalized_references=_safe_references(normalized_references),
                    validation_outcome=validation_outcome,
                    rejection_reason=rejection_reason,
                )
                self.prune()
                if self.event_count() >= MAX_DIAGNOSTIC_EVENTS:
                    return
                payload = event.model_dump_json().encode("utf-8") + b"\n"
                self._append_private(payload)
        except Exception:
            return

    def record_stage_failure(self, *, execution_id: str, stage_id: str, failure_code: str) -> None:
        """Append only bounded stage/error identifiers for failed workflow stages."""
        try:
            with self._lock:
                if not self.read_settings().enabled:
                    return
                event = DiagnosticEvent(
                    occurred_at=self.clock().astimezone(UTC),
                    execution_id=execution_id,
                    stage_id=stage_id,
                    event_type="stage_failure",
                    failure_code=failure_code,
                )
                self.prune()
                if self.event_count() >= MAX_DIAGNOSTIC_EVENTS:
                    return
                payload = event.model_dump_json().encode("utf-8") + b"\n"
                self._append_private(payload)
        except Exception:
            return

    def record_stage_event(
        self,
        *,
        execution_id: str,
        stage_id: str,
        duration_ms: int,
        outcome: Literal["completed", "failed", "skipped"],
        counts: dict[str, int] | None = None,
        model_id: str | None = None,
        error_category: str | None = None,
    ) -> None:
        """Persist operational metadata only; never accept free-form text or content."""
        try:
            safe_counts = {
                key: value
                for key, value in list((counts or {}).items())[:12]
                if re.fullmatch(r"[a-z][a-z0-9_]{0,31}", key)
                and isinstance(value, int)
                and not isinstance(value, bool)
                and 0 <= value <= 1_000_000_000
            }
            with self._lock:
                if not self.read_settings().enabled:
                    return
                event = DiagnosticEvent(
                    occurred_at=self.clock().astimezone(UTC),
                    execution_id=execution_id,
                    stage_id=stage_id,
                    event_type="operational_stage",
                    stage_name=stage_id,
                    duration_ms=max(0, min(duration_ms, 86_400_000)),
                    outcome=outcome,
                    model_id=model_id,
                    counts=safe_counts,
                    failure_code=(
                        error_category
                        if error_category and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", error_category)
                        else None
                    ),
                )
                self.prune()
                if self.event_count() >= MAX_DIAGNOSTIC_EVENTS:
                    return
                self._append_private(event.model_dump_json().encode("utf-8") + b"\n")
        except Exception:
            return

    def read_events(self) -> list[DiagnosticEvent]:
        with self._lock:
            self.prune()
            try:
                payload = self._read_private_file(self.events_path, MAX_DIAGNOSTIC_BYTES)
            except FileNotFoundError:
                return []
            events = []
            for line in payload.splitlines():
                try:
                    events.append(DiagnosticEvent.model_validate_json(line))
                except Exception:
                    continue
            return events

    def record_document_answer_validation(
        self,
        *,
        execution_id: str,
        stage_id: str,
        evidence_ids: list[str],
        model_returned_source_refs: list[str],
        normalized_references: list[str],
        model_output_shape: Literal[
            "not_called", "invalid_json", "invalid_claim_structure", "empty_claims", "claims"
        ],
        claim_count: int | None,
        claims_with_text: int | None,
        validation_outcome: Literal["captured", "passed", "rejected"],
        rejection_reason: Literal[
            "unknown_or_malformed_reference", "required_reference_missing"
        ]
        | None = None,
        failure_code: str | None = None,
    ) -> None:
        """Record bounded Document answer structure and citation metadata, never claim text."""
        try:
            with self._lock:
                if not self.read_settings().enabled:
                    return
                event = DiagnosticEvent(
                    occurred_at=self.clock().astimezone(UTC),
                    execution_id=execution_id,
                    stage_id=stage_id,
                    event_type="document_answer_validation",
                    document_citation_ids=_safe_references(evidence_ids[:32]),
                    model_returned_source_refs=_safe_references(model_returned_source_refs[:32]),
                    normalized_references=_safe_references(normalized_references[:32]),
                    validation_outcome=validation_outcome,
                    rejection_reason=rejection_reason,
                    model_output_shape=model_output_shape,
                    claim_count=claim_count,
                    claims_with_text=claims_with_text,
                    failure_code=failure_code,
                )
                self.prune()
                if self.event_count() >= MAX_DIAGNOSTIC_EVENTS:
                    return
                payload = event.model_dump_json().encode("utf-8") + b"\n"
                self._append_private(payload)
        except Exception:
            return

    def download_bytes(self) -> bytes:
        with self._lock:
            self.prune()
            try:
                return self._read_private_file(self.events_path, MAX_DIAGNOSTIC_BYTES)
            except FileNotFoundError:
                return b""

    def event_count(self) -> int:
        payload = self.download_bytes()
        return sum(1 for line in payload.splitlines() if line)

    def clear(self) -> int:
        with self._lock:
            count = self.event_count()
            self._ensure_directory(create=False)
            try:
                metadata = self.events_path.lstat()
            except FileNotFoundError:
                return 0
            if not self._safe_metadata(metadata):
                raise OSError("Diagnostic event file is unsafe")
            self.events_path.unlink()
            return count

    def prune(self) -> None:
        with self._lock:
            settings = self.read_settings()
            self._ensure_directory(create=False)
            try:
                payload = self._read_private_file(self.events_path, MAX_DIAGNOSTIC_BYTES)
            except FileNotFoundError:
                return
            cutoff = self.clock().astimezone(UTC) - timedelta(hours=settings.retention_hours)
            retained: list[bytes] = []
            for line in payload.splitlines():
                try:
                    event = DiagnosticEvent.model_validate_json(line)
                except Exception:
                    continue
                if event.occurred_at >= cutoff:
                    retained.append(event.model_dump_json().encode("utf-8") + b"\n")
            updated = b"".join(retained)
            if updated != payload:
                self._atomic_write(self.events_path, updated)

    def _ensure_directory(self, *, create: bool) -> None:
        # Check the diagnostics root as well as the owner directory. Otherwise a
        # replaced root symlink could redirect an otherwise safe-looking owner path.
        for directory in (self.directory.parent, self.directory):
            if create:
                directory.mkdir(exist_ok=True, mode=0o700)
            try:
                metadata = directory.lstat()
            except FileNotFoundError:
                if not create:
                    return
                raise
            if (
                stat.S_ISLNK(metadata.st_mode)
                or not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or metadata.st_mode & 0o077
            ):
                raise OSError("Diagnostic directory is unsafe")
            if create:
                os.chmod(directory, 0o700)

    def _read_private_file(self, path: Path, max_bytes: int) -> bytes:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            metadata = os.fstat(descriptor)
            if not self._safe_metadata(metadata) or metadata.st_size > max_bytes:
                raise OSError("Diagnostic file is unsafe or exceeds its size bound")
            return os.read(descriptor, max_bytes + 1)
        finally:
            os.close(descriptor)

    @staticmethod
    def _safe_metadata(metadata: os.stat_result) -> bool:
        return (
            stat.S_ISREG(metadata.st_mode)
            and metadata.st_uid == os.geteuid()
            and not metadata.st_mode & 0o077
        )

    def _append_private(self, payload: bytes) -> None:
        self._ensure_directory(create=True)
        descriptor = os.open(
            self.events_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        try:
            os.fchmod(descriptor, 0o600)
            metadata = os.fstat(descriptor)
            if not self._safe_metadata(metadata):
                raise OSError("Diagnostic event file is unsafe")
            if metadata.st_size + len(payload) > MAX_DIAGNOSTIC_BYTES:
                return
            written = 0
            while written < len(payload):
                written += os.write(descriptor, payload[written:])
        finally:
            os.close(descriptor)

    def _atomic_write(self, path: Path, payload: bytes) -> None:
        fd, temporary = tempfile.mkstemp(prefix=".diagnostics-", dir=self.directory)
        try:
            os.fchmod(fd, 0o600)
            written = 0
            while written < len(payload):
                written += os.write(fd, payload[written:])
            os.fsync(fd)
            os.close(fd)
            fd = -1
            os.replace(temporary, path)
        finally:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def _safe_references(values: list[str]) -> list[str]:
    safe: list[str] = []
    for value in values[:32]:
        candidate = value.strip() if isinstance(value, str) else ""
        identifier_like = (
            _IDENTIFIER_TOKEN.fullmatch(candidate)
            and any(char.isalpha() for char in candidate)
            and (
                any(char.isdigit() for char in candidate)
                or _REFERENCE_MARKER.search(candidate)
            )
        )
        if len(candidate) <= MAX_REFERENCE_LENGTH and (
            _REFERENCE_WRAPPER.fullmatch(candidate) or identifier_like
        ):
            safe.append(candidate)
        else:
            safe.append(REDACTED_REFERENCE)
    return safe
