"""Private artifact storage with deterministic metadata and source provenance."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from core.artifacts.renderer import CONTENT_TYPES, validate_rendered


class ArtifactRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: UUID
    document_id: UUID | None
    format: str = Field(pattern=r"^(pdf|docx|xlsx|pptx)$")
    filename: str
    content_type: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size_bytes: int = Field(gt=0, le=8 * 1024 * 1024)
    validation_status: Literal["passed"] = "passed"
    created_at: datetime


class ArtifactLimitExceeded(Exception):
    """The bounded local artifact store has reached its configured limit."""


class ArtifactStore:
    def __init__(
        self,
        root: Path,
        max_storage_bytes: int = 512 * 1024 * 1024,
        max_artifacts: int = 500,
    ) -> None:
        if max_storage_bytes < 8 * 1024 * 1024 or max_artifacts < 1:
            raise ValueError("Artifact storage limits are invalid")
        self.root = root
        self.max_storage_bytes = max_storage_bytes
        self.max_artifacts = max_artifacts
        self._lock = threading.Lock()

    def create(
        self,
        document_id: UUID | None,
        extension: str,
        data: bytes,
        provenance: dict,
        *,
        filename: str | None = None,
    ) -> ArtifactRecord:
        if extension not in CONTENT_TYPES or not data or len(data) > 8 * 1024 * 1024:
            raise ValueError("invalid artifact payload")
        validate_rendered(data, extension)
        self._ensure_root()
        provenance_bytes = json.dumps(provenance, sort_keys=True, ensure_ascii=False).encode(
            "utf-8"
        )
        if len(provenance_bytes) > 64 * 1024:
            raise ValueError("provenance exceeds the configured limit")
        artifact_id = uuid4()
        artifact_filename = filename or f"{artifact_id}.{extension}"
        if (
            Path(artifact_filename).name != artifact_filename
            or not re.fullmatch(
                rf"[A-Za-z0-9][A-Za-z0-9._-]{{0,174}}\.{re.escape(extension)}",
                artifact_filename,
            )
        ):
            raise ValueError("invalid artifact filename")
        record = ArtifactRecord(
            artifact_id=artifact_id,
            document_id=document_id,
            format=extension,
            filename=artifact_filename,
            content_type=CONTENT_TYPES[extension],
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            created_at=datetime.now(UTC),
        )
        metadata_bytes = record.model_dump_json().encode("utf-8")
        with self._lock:
            used_bytes, artifact_count = self._current_usage()
            required_bytes = len(data) + len(provenance_bytes) + len(metadata_bytes)
            if (
                artifact_count >= self.max_artifacts
                or used_bytes + required_bytes > self.max_storage_bytes
            ):
                raise ArtifactLimitExceeded
            directory = Path(tempfile.mkdtemp(prefix=".artifact-", dir=self.root))
            os.chmod(directory, 0o700)
            try:
                _write_private(directory / artifact_filename, data)
                _write_private(
                    directory / "metadata.json",
                    metadata_bytes,
                )
                _write_private(directory / "provenance.json", provenance_bytes)
                os.rename(directory, self._directory(artifact_id))
            except Exception:
                shutil.rmtree(directory, ignore_errors=True)
                raise
        return record

    def get(self, artifact_id: UUID) -> tuple[ArtifactRecord, bytes]:
        self._ensure_root()
        directory = self._directory(artifact_id)
        if directory.is_symlink() or not directory.is_dir():
            raise FileNotFoundError
        try:
            meta_path = directory / "metadata.json"
            if meta_path.is_symlink():
                raise FileNotFoundError
            record = ArtifactRecord.model_validate_json(meta_path.read_bytes())
            content_path = directory / record.filename
            if content_path.is_symlink() or record.artifact_id != artifact_id:
                raise FileNotFoundError
            data = content_path.read_bytes()
            if hashlib.sha256(data).hexdigest() != record.sha256 or len(data) != record.size_bytes:
                raise FileNotFoundError
            return record, data
        except (OSError, ValueError):
            raise FileNotFoundError from None

    def get_provenance(self, artifact_id: UUID) -> dict[str, object]:
        self._ensure_root()
        directory = self._directory(artifact_id)
        path = directory / "provenance.json"
        if directory.is_symlink() or path.is_symlink() or not path.is_file():
            raise FileNotFoundError
        try:
            payload = path.read_bytes()
            if len(payload) > 64 * 1024:
                raise FileNotFoundError
            value = json.loads(payload)
            if not isinstance(value, dict):
                raise FileNotFoundError
            return value
        except (OSError, ValueError, TypeError):
            raise FileNotFoundError from None

    def delete(self, artifact_id: UUID) -> None:
        self._ensure_root()
        directory = self._directory(artifact_id)
        if directory.is_symlink() or not directory.is_dir():
            raise FileNotFoundError
        with self._lock:
            shutil.rmtree(directory)

    def _current_usage(self) -> tuple[int, int]:
        used_bytes = 0
        artifact_count = 0
        for directory in self.root.iterdir():
            if directory.name.startswith(".") or directory.is_symlink() or not directory.is_dir():
                continue
            try:
                UUID(directory.name)
            except ValueError:
                continue
            artifact_count += 1
            for path in directory.iterdir():
                if path.is_file() and not path.is_symlink():
                    used_bytes += path.stat().st_size
        return used_bytes, artifact_count

    def _ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.root.is_symlink() or not self.root.is_dir():
            raise RuntimeError("The artifact data directory must be a real directory")
        os.chmod(self.root, 0o700)

    def _directory(self, artifact_id: UUID) -> Path:
        return self.root / str(artifact_id)


def _write_private(path: Path, data: bytes) -> None:
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        path.unlink(missing_ok=True)
        raise
