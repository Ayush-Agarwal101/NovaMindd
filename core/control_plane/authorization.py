"""Default-deny policy evaluation and fail-closed audit coordination."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from core.control_plane.audit import AuditEvent, AuditSink, AuditUnavailable


class DecisionOutcome(StrEnum):
    ALLOWED = "allowed"
    DENIED = "denied"
    APPROVAL_REQUIRED = "approval_required"
    INDETERMINATE = "indeterminate"


class AuthorizationRequest(BaseModel):
    """Trusted application context plus an opaque digest of validated arguments."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")
    principal_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")
    permissions: frozenset[str] = frozenset()
    action: str = Field(pattern=r"^[a-z][a-z0-9_.:-]{0,127}$")
    resource_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,256}$")
    argument_digest: str = Field(pattern=r"^[a-f0-9]{64}$")

    @classmethod
    def from_validated_arguments(
        cls,
        *,
        request_id: str,
        principal_id: str,
        permissions: frozenset[str],
        action: str,
        resource_id: str,
        arguments: object,
    ) -> AuthorizationRequest:
        """Hash deterministic JSON for audit binding; never pass raw arguments to policy."""
        try:
            encoded = json.dumps(
                arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("Validated arguments must be JSON-serializable") from exc
        return cls(
            request_id=request_id,
            principal_id=principal_id,
            permissions=permissions,
            action=action,
            resource_id=resource_id,
            argument_digest=hashlib.sha256(encoded).hexdigest(),
        )


class PolicyDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: DecisionOutcome
    policy_version: str
    reason_code: str


class AuthorizationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: DecisionOutcome
    policy_version: str
    reason_code: str
    audit_error: str | None = None

    @property
    def may_proceed(self) -> bool:
        return self.outcome is DecisionOutcome.ALLOWED and self.audit_error is None


class PolicyEngine(Protocol):
    def evaluate(self, request: AuthorizationRequest) -> PolicyDecision:
        """Evaluate a request without side effects."""


@dataclass(frozen=True, slots=True)
class PolicyRule:
    action: str
    required_permission: str
    approval_required: bool = False


class StaticPolicyEngine:
    """Small explicit rule set; unknown actions and missing permissions deny."""

    def __init__(self, rules: tuple[PolicyRule, ...], version: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", version):
            raise ValueError("Policy version must be a non-empty identifier")
        if len({rule.action for rule in rules}) != len(rules):
            raise ValueError("Policy action rules must be unique")
        if any(
            not re.fullmatch(r"[a-z][a-z0-9_.:-]{0,127}", rule.action)
            or not re.fullmatch(r"[a-z][a-z0-9_.:-]{0,127}", rule.required_permission)
            for rule in rules
        ):
            raise ValueError("Policy action and permission identifiers must be valid")
        self._rules = {rule.action: rule for rule in rules}
        self.version = version

    def evaluate(self, request: AuthorizationRequest) -> PolicyDecision:
        rule = self._rules.get(request.action)
        if rule is None:
            return PolicyDecision(
                outcome=DecisionOutcome.DENIED,
                policy_version=self.version,
                reason_code="action_not_registered",
            )
        if rule.required_permission not in request.permissions:
            return PolicyDecision(
                outcome=DecisionOutcome.DENIED,
                policy_version=self.version,
                reason_code="permission_missing",
            )
        if rule.approval_required:
            return PolicyDecision(
                outcome=DecisionOutcome.APPROVAL_REQUIRED,
                policy_version=self.version,
                reason_code="human_approval_required",
            )
        return PolicyDecision(
            outcome=DecisionOutcome.ALLOWED,
            policy_version=self.version,
            reason_code="explicit_policy_allow",
        )


class AuthorizationGate:
    """Evaluate and record decisions before a caller performs a sensitive action."""

    def __init__(self, policy: PolicyEngine, audit: AuditSink) -> None:
        self.policy = policy
        self.audit = audit

    def authorize(self, request: AuthorizationRequest) -> AuthorizationResult:
        try:
            decision = self.policy.evaluate(request)
        except Exception:
            decision = PolicyDecision(
                outcome=DecisionOutcome.INDETERMINATE,
                policy_version="unavailable",
                reason_code="policy_evaluation_error",
            )

        event = AuditEvent(
            request_id=request.request_id,
            principal_id=request.principal_id,
            action=request.action,
            resource_id=request.resource_id,
            argument_digest=request.argument_digest,
            outcome=decision.outcome.value,
            policy_version=decision.policy_version,
            reason_code=decision.reason_code,
        )
        try:
            self.audit.append(event)
        except Exception as exc:
            audit_error = (
                exc.code if isinstance(exc, AuditUnavailable) else "audit_storage_unavailable"
            )
            if decision.outcome is DecisionOutcome.ALLOWED:
                return AuthorizationResult(
                    outcome=DecisionOutcome.INDETERMINATE,
                    policy_version=decision.policy_version,
                    reason_code="audit_unavailable",
                    audit_error=audit_error,
                )
            return AuthorizationResult(
                outcome=decision.outcome,
                policy_version=decision.policy_version,
                reason_code=decision.reason_code,
                audit_error=audit_error,
            )
        return AuthorizationResult(
            outcome=decision.outcome,
            policy_version=decision.policy_version,
            reason_code=decision.reason_code,
        )
