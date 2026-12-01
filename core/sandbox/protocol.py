"""Authenticated gateway protocol for the fixed sandbox runner process."""

from __future__ import annotations

import hmac
import json
import secrets
import time
from typing import Protocol

from core.sandbox.bubblewrap import SandboxError


class RunnerTransport(Protocol):
    async def run(self, operation_id: str, payload: bytes) -> bytes: ...


class AuthenticatedRunnerClient:
    """Sign gateway requests and verify runner responses over the child-process pipe."""

    def __init__(self, transport: RunnerTransport, key: bytes) -> None:
        if len(key) < 32:
            raise ValueError("Runner protocol key must contain at least 32 bytes")
        self.transport = transport
        self._key = key

    async def execute(self, operation_id: str, request: dict[str, object]) -> bytes:
        envelope = {
            "operation_id": operation_id,
            "issued_at": int(time.time()),
            "nonce": secrets.token_hex(16),
            "request": request,
        }
        signature = hmac.digest(self._key, _canonical(envelope), "sha256").hex()
        wire = {**envelope, "signature": signature}
        output = await self.transport.run(operation_id, _canonical(wire))
        try:
            response = json.loads(output)
            body = response["response"]
            received_signature = response["signature"]
            expected = hmac.digest(self._key, _canonical(body), "sha256").hex()
            if not isinstance(body, dict) or not isinstance(received_signature, str):
                raise ValueError("invalid runner response")
            if not hmac.compare_digest(received_signature, expected):
                raise ValueError("invalid runner response signature")
            return _canonical(body)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise SandboxError("runner_response_invalid") from exc


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
