"""Small private, atomic persistence for platform-level model and network settings."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Pipeline = Literal["document", "vision", "coding", "reasoning"]
ResourceMode = Literal["automatic", "manual"]
DetailedCaptureMode = Literal["off", "next", "always"]


class PlatformSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    default_models: dict[Pipeline, str | None] = Field(
        default_factory=lambda: {
            "document": "qwen2.5:3b",
            "vision": "qwen3-vl:2b-instruct-q4_K_M",
            "coding": "qwen2.5-coder:7b",
            "reasoning": "qwen2.5:3b",
        }
    )
    resource_mode: ResourceMode = "automatic"
    manual_vram_budget_mib: int = Field(default=4096, ge=512, le=131072)
    vram_reserve_mib: int = Field(default=1024, ge=0, le=65536)
    # Guards application-managed Ollama HTTP egress; it is not a host firewall.
    allow_internet: bool = False
    allow_model_downloads: bool = False
    allow_python_package_install: bool = False
    detailed_capture_mode: DetailedCaptureMode = "off"

    @model_validator(mode="after")
    def enforce_supported_permissions(self) -> PlatformSettings:
        expected = {"document", "vision", "coding", "reasoning"}
        if set(self.default_models) != expected:
            raise ValueError("All four pipeline defaults must be present")
        if self.resource_mode not in {"automatic", "manual"}:
            raise ValueError("Resource mode must be automatic or manual")
        for model_id in self.default_models.values():
            if model_id is not None and (
                not model_id.strip()
                or len(model_id) > 128
                or any(ord(char) < 32 for char in model_id)
            ):
                raise ValueError("Model default identifier is invalid")
        if self.allow_model_downloads or self.allow_python_package_install:
            raise ValueError("Model downloads and package installation are not implemented")
        return self


class PlatformSettingsStore:
    """Persist validated JSON under a private directory; reject symlink/unsafe files."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> PlatformSettings:
        if not self.path.exists() and not self.path.is_symlink():
            return PlatformSettings()
        try:
            self._check_parent(create=False)
            descriptor = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            return PlatformSettings()
        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or metadata.st_mode & 0o077
                or metadata.st_size > 16_384
            ):
                raise RuntimeError("Platform settings file has unsafe ownership, mode, or size")
            raw = os.read(descriptor, 16_385)
        finally:
            os.close(descriptor)
        try:
            return PlatformSettings.model_validate_json(raw)
        except ValidationError as exc:
            raise RuntimeError("Platform settings are invalid; refusing to use them") from exc

    def write(self, settings: PlatformSettings) -> None:
        self._check_parent(create=True)
        fd, temporary = tempfile.mkstemp(prefix=".platform-settings-", dir=self.path.parent)
        try:
            os.fchmod(fd, 0o600)
            payload = settings.model_dump_json().encode("utf-8")
            if os.write(fd, payload) != len(payload):
                raise OSError("short write while saving platform settings")
            os.fsync(fd)
            os.close(fd)
            fd = -1
            os.replace(temporary, self.path)
            parent_fd = os.open(self.path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        finally:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    def _check_parent(self, *, create: bool) -> None:
        parent = self.path.parent
        if create:
            parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            metadata = parent.lstat()
        except FileNotFoundError as exc:
            raise RuntimeError("Platform settings directory is unavailable") from exc
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or (not create and metadata.st_mode & 0o077)
        ):
            raise RuntimeError("Platform settings directory is unsafe")
        if create:
            os.chmod(parent, 0o700)
