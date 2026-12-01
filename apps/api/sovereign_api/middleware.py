"""Loopback workbench request boundary middleware."""

from __future__ import annotations

import hashlib
import ipaddress
import json
from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from core.control_plane.audit import AuditEvent, AuditSink
from core.control_plane.identity import LocalSessionIdentity


class _BodySizeLimitExceeded(BaseException):
    """Escape multipart parser error conversion so the ASGI boundary returns 413."""


class RequestIDMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_request_id)


class LoopbackClientMiddleware:
    def __init__(self, app: ASGIApp, audit: AuditSink | None = None) -> None:
        self.app = app
        self.audit = audit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        try:
            is_loopback = client is not None and ipaddress.ip_address(client[0]).is_loopback
        except ValueError:
            is_loopback = False
        if not is_loopback:
            request_id = scope.get("state", {}).get("request_id", "unknown")
            audit_failed = _audit_boundary_denial(
                self.audit, request_id, "session.loopback", scope.get("method", "GET")
            )
            body = json.dumps(
                {
                    "error": {
                        "code": "client_not_local",
                        "message": "Only loopback clients are allowed.",
                        "request_id": request_id,
                    }
                }
            ).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 403,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                        *([(b"x-audit-status", b"unavailable")] if audit_failed else []),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)


class LocalSessionAuthenticationMiddleware:
    """Require the private local bearer token for every route except health."""

    def __init__(
        self, app: ASGIApp, identity: LocalSessionIdentity, audit: AuditSink | None = None
    ) -> None:
        self.app = app
        self.identity = identity
        self.audit = audit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") == "/health":
            await self.app(scope, receive, send)
            return

        authorization = [
            value.decode("latin-1")
            for key, value in scope.get("headers", [])
            if key.lower() == b"authorization"
        ]
        token = None
        if len(authorization) == 1 and authorization[0].startswith("Bearer "):
            token = authorization[0][7:]
        principal = self.identity.authenticate(token)
        if principal is None:
            request_id = scope.get("state", {}).get("request_id", "unknown")
            audit_failed = _audit_boundary_denial(
                self.audit, request_id, "session.authenticate", scope.get("method", "GET")
            )
            body = json.dumps(
                {
                    "error": {
                        "code": "authentication_required",
                        "message": "A valid local workbench session is required.",
                        "request_id": request_id,
                    }
                }
            ).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                        (b"www-authenticate", b"Bearer"),
                        *([(b"x-audit-status", b"unavailable")] if audit_failed else []),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        state = scope.setdefault("state", {})
        state["principal_id"] = principal.principal_id
        state["permissions"] = principal.permissions
        await self.app(scope, receive, send)


class BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_length = next(
            (value for key, value in scope.get("headers", []) if key.lower() == b"content-length"),
            None,
        )
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    await self._send_too_large(scope, send)
                    return
            except ValueError:
                await self._send_too_large(scope, send)
                return

        body_bytes = 0
        response_started = False

        async def send_tracked(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        async def receive_limited() -> Message:
            nonlocal body_bytes
            message = await receive()
            if message["type"] == "http.request":
                body_bytes += len(message.get("body", b""))
                if body_bytes > self.max_bytes:
                    raise _BodySizeLimitExceeded
            return message

        try:
            await self.app(scope, receive_limited, send_tracked)
        except _BodySizeLimitExceeded:
            if not response_started:
                await self._send_too_large(scope, send)

    @staticmethod
    async def _send_too_large(scope: Scope, send: Send) -> None:
        request_id = scope.get("state", {}).get("request_id", "unknown")
        body = json.dumps(
            {
                "error": {
                    "code": "request_too_large",
                    "message": "The request exceeds the configured size limit.",
                    "request_id": request_id,
                }
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class OriginProtectionMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        allowed_origin: str,
        require_origin_on_unsafe: bool = False,
        audit: AuditSink | None = None,
    ) -> None:
        self.app = app
        self.allowed_origin = allowed_origin
        self.require_origin_on_unsafe = require_origin_on_unsafe
        self.audit = audit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        origins = [
            value.decode("latin-1")
            for key, value in scope.get("headers", [])
            if key.lower() == b"origin"
        ]
        unsafe_without_origin = (
            self.require_origin_on_unsafe
            and scope.get("method") in {"POST", "PUT", "PATCH", "DELETE"}
            and not origins
        )
        if (
            len(origins) > 1
            or (origins and origins[0] != self.allowed_origin)
            or unsafe_without_origin
        ):
            request_id = scope.get("state", {}).get("request_id", "unknown")
            audit_failed = _audit_boundary_denial(
                self.audit, request_id, "session.origin", scope.get("method", "GET")
            )
            body = json.dumps(
                {
                    "error": {
                        "code": "origin_not_allowed",
                        "message": "Origin not allowed.",
                        "request_id": request_id,
                    }
                }
            ).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 403,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                        *([(b"x-audit-status", b"unavailable")] if audit_failed else []),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)


def _audit_boundary_denial(
    audit: AuditSink | None, request_id: str, action: str, method: str
) -> bool:
    if audit is None:
        return False
    try:
        audit.append(
            AuditEvent(
                request_id=request_id,
                principal_id="unauthenticated",
                action=action,
                resource_id="api",
                argument_digest=hashlib.sha256(
                    method.encode("ascii", errors="replace")
                ).hexdigest(),
                outcome="denied",
                policy_version="local-auth-v1",
                reason_code="boundary_check_failed",
            )
        )
    except Exception:
        return True
    return False
