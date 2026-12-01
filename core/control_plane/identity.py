"""Local bearer-session identity tied to the operating-system account."""

from __future__ import annotations

import hmac
import os
import secrets
import stat
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class LocalPrincipal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    principal_id: str
    permissions: frozenset[str]


class LocalSessionIdentity:
    """Owns a private bearer token and derives authority from server-side OS identity.

    The token is delivered to the operator through the server terminal. It is never
    accepted from model output or translated from a client-supplied role.
    """

    def __init__(self, token_file: Path, api_token: str | None = None) -> None:
        self.token_file = token_file
        self._token: str | None = api_token
        self.principal = LocalPrincipal(
            principal_id=f"osuid:{os.geteuid()}",
            permissions=frozenset(
                {
                    "document:list",
                    "document:read",
                    "document:ingest",
                    "document:delete",
                    "artifact:create",
                    "artifact:read",
                    "vision:analyze",
                    "coding:analyze",
                    "coding:execute",
                    "coding:model",
                    "reasoning:analyze",
                    "workflow:run",
                    "platform:read",
                    "platform:configure",
                    "model:manage",
                }
            ),
        )

    def load_or_create(self) -> str:
        self.token_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.token_file.parent.is_symlink() or not self.token_file.parent.is_dir():
            raise RuntimeError("The local credential directory must be a real directory")
        os.chmod(self.token_file.parent, 0o700)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(self.token_file, flags)
        except FileNotFoundError:
            token = secrets.token_urlsafe(32)
            try:
                descriptor = os.open(
                    self.token_file,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                )
            except FileExistsError:
                return self.load_or_create()
            try:
                encoded = token.encode("ascii")
                if os.write(descriptor, encoded) != len(encoded):
                    raise OSError("short write while creating local API credential")
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            self._token = token
            return token

        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or metadata.st_mode & 0o077
            ):
                raise RuntimeError("The local API credential file has unsafe ownership or mode")
            token = os.read(descriptor, 256).decode("ascii").strip()
            if len(token) < 40 or len(token) > 128:
                raise RuntimeError("The local API credential file is invalid")
            self._token = token
            return token
        finally:
            os.close(descriptor)

    def authenticate(self, candidate: str | None) -> LocalPrincipal | None:
        if self._token is None or candidate is None or len(candidate) > 128:
            return None
        if not hmac.compare_digest(self._token, candidate):
            return None
        return self.principal
