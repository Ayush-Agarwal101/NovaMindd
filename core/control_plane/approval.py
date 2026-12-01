"""One-use, expiring human approval capabilities bound to an exact operation."""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, replace
from uuid import UUID, uuid4

from core.control_plane.audit import AuditEvent, AuditSink, AuditUnavailable
from core.control_plane.authorization import AuthorizationRequest


class ApprovalRejected(Exception):
    """An approval is missing, expired, consumed, or bound to another request."""


class ApprovalCapacityExceeded(Exception):
    """The bounded in-memory approval store is full."""


@dataclass(frozen=True, slots=True)
class _Approval:
    approval_id: UUID
    principal_id: str
    action: str
    resource_id: str
    argument_digest: str
    policy_version: str
    expires_at: float
    approved: bool = False


class HumanApprovalService:
    """Ephemeral approvals; only the authenticated API's human-approval route calls approve."""

    def __init__(self, audit: AuditSink, ttl_seconds: int = 60, max_pending: int = 128) -> None:
        if not 1 <= ttl_seconds <= 300:
            raise ValueError("Approval lifetime must be between 1 and 300 seconds")
        if not 1 <= max_pending <= 1024:
            raise ValueError("Pending approval bound must be between 1 and 1024")
        self.audit = audit
        self.ttl_seconds = ttl_seconds
        self.max_pending = max_pending
        self._approvals: dict[UUID, _Approval] = {}
        self._lock = threading.Lock()

    def issue(self, request: AuthorizationRequest, policy_version: str) -> UUID:
        approval_id = uuid4()
        with self._lock:
            self._purge_expired()
            if len(self._approvals) >= self.max_pending:
                raise ApprovalCapacityExceeded
            self._approvals[approval_id] = _Approval(
                approval_id=approval_id,
                principal_id=request.principal_id,
                action=request.action,
                resource_id=request.resource_id,
                argument_digest=request.argument_digest,
                policy_version=policy_version,
                expires_at=time.monotonic() + self.ttl_seconds,
            )
        return approval_id

    def approve(self, approval_id: UUID, principal_id: str, request_id: str) -> None:
        with self._lock:
            try:
                approval = self._get(approval_id)
            except ApprovalRejected:
                self._record_rejection(approval_id, principal_id, request_id)
                raise
            if approval.principal_id != principal_id or approval.approved:
                self._record_rejection(approval_id, principal_id, request_id, approval)
                raise ApprovalRejected
            try:
                self.audit.append(
                    AuditEvent(
                        request_id=request_id,
                        principal_id=principal_id,
                        action=approval.action,
                        resource_id=approval.resource_id,
                        argument_digest=approval.argument_digest,
                        outcome="approval_granted",
                        policy_version=approval.policy_version,
                        reason_code="authenticated_human_approval",
                    )
                )
            except Exception as exc:
                raise AuditUnavailable("audit_storage_unavailable") from exc
            self._approvals[approval_id] = replace(approval, approved=True)

    def consume(
        self, approval_id: UUID, request: AuthorizationRequest, policy_version: str
    ) -> None:
        with self._lock:
            try:
                approval = self._get(approval_id)
            except ApprovalRejected:
                self._record_rejection(
                    approval_id,
                    request.principal_id,
                    request.request_id,
                    request=request,
                )
                raise
            if (
                not approval.approved
                or approval.principal_id != request.principal_id
                or approval.action != request.action
                or approval.resource_id != request.resource_id
                or approval.argument_digest != request.argument_digest
                or approval.policy_version != policy_version
            ):
                self._record_rejection(
                    approval_id, request.principal_id, request.request_id, approval, request
                )
                raise ApprovalRejected
            try:
                self.audit.append(
                    AuditEvent(
                        request_id=request.request_id,
                        principal_id=request.principal_id,
                        action=request.action,
                        resource_id=request.resource_id,
                        argument_digest=request.argument_digest,
                        outcome="allowed",
                        policy_version=policy_version,
                        reason_code="approval_bound_to_operation",
                    )
                )
            except Exception as exc:
                raise AuditUnavailable("audit_storage_unavailable") from exc
            del self._approvals[approval_id]

    def _get(self, approval_id: UUID) -> _Approval:
        approval = self._approvals.get(approval_id)
        if approval is None or approval.expires_at <= time.monotonic():
            self._approvals.pop(approval_id, None)
            raise ApprovalRejected
        return approval

    def _purge_expired(self) -> None:
        now = time.monotonic()
        for approval_id, approval in tuple(self._approvals.items()):
            if approval.expires_at <= now:
                del self._approvals[approval_id]

    def _record_rejection(
        self,
        approval_id: UUID,
        principal_id: str,
        request_id: str,
        approval: _Approval | None = None,
        request: AuthorizationRequest | None = None,
    ) -> None:
        action = (
            request.action
            if request is not None
            else (approval.action if approval is not None else "approval.approve")
        )
        resource_id = (
            request.resource_id
            if request is not None
            else (approval.resource_id if approval is not None else str(approval_id))
        )
        digest = (
            request.argument_digest
            if request is not None
            else (
                approval.argument_digest
                if approval is not None
                else hashlib.sha256(str(approval_id).encode("ascii")).hexdigest()
            )
        )
        version = approval.policy_version if approval is not None else "approval-v1"
        try:
            self.audit.append(
                AuditEvent(
                    request_id=request_id,
                    principal_id=principal_id,
                    action=action,
                    resource_id=resource_id,
                    argument_digest=digest,
                    outcome="denied",
                    policy_version=version,
                    reason_code="approval_invalid",
                )
            )
        except Exception as exc:
            raise AuditUnavailable("audit_storage_unavailable") from exc
