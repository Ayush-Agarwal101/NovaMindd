from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.control_plane.audit import AuditEvent, AuditUnavailable, JsonlAuditSink
from core.control_plane.authorization import (
    AuthorizationGate,
    AuthorizationRequest,
    DecisionOutcome,
    PolicyDecision,
    PolicyRule,
    StaticPolicyEngine,
)
from core.control_plane.identity import LocalSessionIdentity


def request(*, permissions: frozenset[str] = frozenset()) -> AuthorizationRequest:
    return AuthorizationRequest.from_validated_arguments(
        request_id="req-123",
        principal_id="local-service",
        permissions=permissions,
        action="document.export",
        resource_id="doc-123",
        arguments={"format": "csv", "columns": ["name", "pressure"]},
    )


def test_policy_defaults_to_deny_and_audits_decision_without_raw_arguments(
    tmp_path: Path,
) -> None:
    sink = JsonlAuditSink(tmp_path / "audit" / "events.jsonl")
    gate = AuthorizationGate(StaticPolicyEngine((), "policy-v1"), sink)

    result = gate.authorize(request(permissions=frozenset({"document:export"})))

    assert result.outcome is DecisionOutcome.DENIED
    event = json.loads((tmp_path / "audit" / "events.jsonl").read_text())
    assert event["outcome"] == "denied"
    assert event["reason_code"] == "action_not_registered"
    assert "columns" not in event
    assert event["argument_digest"] == request().argument_digest
    assert (tmp_path / "audit").stat().st_mode & 0o077 == 0
    assert (tmp_path / "audit" / "events.jsonl").stat().st_mode & 0o077 == 0


def test_explicit_permission_allows_only_registered_action(tmp_path: Path) -> None:
    gate = AuthorizationGate(
        StaticPolicyEngine((PolicyRule("document.export", "document:export"),), "policy-v2"),
        JsonlAuditSink(tmp_path / "events.jsonl"),
    )

    result = gate.authorize(request(permissions=frozenset({"document:export"})))

    assert result.may_proceed
    assert result.outcome is DecisionOutcome.ALLOWED
    assert result.policy_version == "policy-v2"


def test_missing_permission_denies_even_when_action_is_registered(tmp_path: Path) -> None:
    gate = AuthorizationGate(
        StaticPolicyEngine((PolicyRule("document.export", "document:export"),), "policy-v2"),
        JsonlAuditSink(tmp_path / "events.jsonl"),
    )

    result = gate.authorize(request())

    assert result.outcome is DecisionOutcome.DENIED
    assert result.reason_code == "permission_missing"


def test_approval_required_cannot_be_treated_as_an_allow(tmp_path: Path) -> None:
    gate = AuthorizationGate(
        StaticPolicyEngine(
            (PolicyRule("document.export", "document:export", approval_required=True),),
            "policy-v3",
        ),
        JsonlAuditSink(tmp_path / "events.jsonl"),
    )

    result = gate.authorize(request(permissions=frozenset({"document:export"})))

    assert result.outcome is DecisionOutcome.APPROVAL_REQUIRED
    assert not result.may_proceed


def test_audit_failure_turns_permit_into_indeterminate(tmp_path: Path, monkeypatch) -> None:
    sink = JsonlAuditSink(tmp_path / "events.jsonl")

    def fail(_event: AuditEvent) -> None:
        raise AuditUnavailable("disk_full")

    monkeypatch.setattr(sink, "append", fail)
    gate = AuthorizationGate(
        StaticPolicyEngine((PolicyRule("document.export", "document:export"),), "policy-v2"),
        sink,
    )

    result = gate.authorize(request(permissions=frozenset({"document:export"})))

    assert result.outcome is DecisionOutcome.INDETERMINATE
    assert result.reason_code == "audit_unavailable"
    assert result.audit_error == "disk_full"
    assert not result.may_proceed


def test_audit_failure_does_not_turn_a_denial_into_permission(tmp_path: Path, monkeypatch) -> None:
    sink = JsonlAuditSink(tmp_path / "events.jsonl")
    monkeypatch.setattr(sink, "append", lambda _event: (_ for _ in ()).throw(AuditUnavailable()))
    gate = AuthorizationGate(StaticPolicyEngine((), "policy-v1"), sink)

    result = gate.authorize(request())

    assert result.outcome is DecisionOutcome.DENIED
    assert result.audit_error is not None
    assert not result.may_proceed


def test_policy_exception_fails_closed_and_is_recorded(tmp_path: Path) -> None:
    class BrokenPolicy:
        def evaluate(self, _request: AuthorizationRequest) -> PolicyDecision:
            raise RuntimeError("do not expose internal policy error")

    sink = JsonlAuditSink(tmp_path / "events.jsonl")
    result = AuthorizationGate(BrokenPolicy(), sink).authorize(request())
    event = json.loads((tmp_path / "events.jsonl").read_text())

    assert result.outcome is DecisionOutcome.INDETERMINATE
    assert result.reason_code == "policy_evaluation_error"
    assert event["outcome"] == "indeterminate"
    assert "internal policy error" not in (tmp_path / "events.jsonl").read_text()


def test_audit_size_limit_fails_without_truncating_existing_events(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    sink = JsonlAuditSink(path, max_bytes=4096, max_rotated_files=0)
    event = AuditEvent(
        request_id="req-123",
        principal_id="local-service",
        action="document.export",
        resource_id="doc-123",
        argument_digest="a" * 64,
        outcome="denied",
        policy_version="policy-v1",
        reason_code="permission_missing",
    )
    sink.append(event)
    original = path.read_bytes()
    sink.max_bytes = len(original)

    with pytest.raises(AuditUnavailable, match="audit_log_limit_reached"):
        sink.append(event)

    assert path.read_bytes() == original


def test_audit_sink_rotates_bounded_archives_and_preserves_read_and_clear(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    sink = JsonlAuditSink(path, max_bytes=4096, max_rotated_files=2)
    for idx in range(30):
        principal = "user-a" if idx % 2 == 0 else "user-b"
        sink.append(
            AuditEvent(
                request_id=f"req-{idx}",
                principal_id=principal,
                action="document.answer",
                resource_id=f"doc-{idx}",
                argument_digest="a" * 64,
                outcome="allowed",
                policy_version="policy-v1",
                reason_code="permitted",
            )
        )

    assert (tmp_path / "events.jsonl").exists()
    assert (tmp_path / "events.jsonl.1").exists()
    assert (tmp_path / "events.jsonl.2").exists()
    assert not (tmp_path / "events.jsonl.3").exists()

    user_a_events = sink.read_events("user-a", limit=None)
    assert user_a_events
    assert [e.request_id for e in user_a_events] == sorted(
        [e.request_id for e in user_a_events],
        key=lambda rid: int(rid.split("-")[1]),
    )
    removed = sink.clear_principal("user-a")
    assert removed == len(user_a_events)
    assert sink.read_events("user-a", limit=None) == []
    assert sink.read_events("user-b", limit=None)


def test_audit_sink_rejects_symlink_target_without_touching_target(tmp_path: Path) -> None:
    target = tmp_path / "outside.jsonl"
    target.write_text("private marker", encoding="utf-8")
    log_path = tmp_path / "audit.jsonl"
    log_path.symlink_to(target)
    sink = JsonlAuditSink(log_path)
    event = AuditEvent(
        request_id="req-123",
        principal_id="local-service",
        action="document.export",
        resource_id="doc-123",
        argument_digest="a" * 64,
        outcome="allowed",
        policy_version="policy-v1",
        reason_code="explicit_policy_allow",
    )

    with pytest.raises(AuditUnavailable):
        sink.append(event)

    assert target.read_text(encoding="utf-8") == "private marker"


def test_local_identity_persists_private_token_and_ignores_client_permissions(
    tmp_path: Path,
) -> None:
    token_file = tmp_path / "auth" / "api-token"
    identity = LocalSessionIdentity(token_file)
    token = identity.load_or_create()
    reloaded = LocalSessionIdentity(token_file)

    assert reloaded.load_or_create() == token
    assert reloaded.authenticate(token) == identity.principal
    assert reloaded.authenticate("incorrect") is None
    assert reloaded.authenticate("x" * 100_000) is None
    assert identity.principal.principal_id.startswith("osuid:")
    assert token_file.stat().st_mode & 0o077 == 0
    assert token_file.parent.stat().st_mode & 0o077 == 0


def test_human_approval_is_expiring_single_use_and_bound_to_principal(tmp_path: Path) -> None:
    from core.control_plane.approval import ApprovalRejected, HumanApprovalService

    sink = JsonlAuditSink(tmp_path / "events.jsonl")
    service = HumanApprovalService(sink, ttl_seconds=1)
    auth_request = request(permissions=frozenset({"document:export"}))
    approval_id = service.issue(auth_request, "policy-v1")

    with pytest.raises(ApprovalRejected):
        service.approve(approval_id, "osuid:wrong", "req-approve")

    service.approve(approval_id, "local-service", "req-approve")
    service.consume(approval_id, auth_request, "policy-v1")
    with pytest.raises(ApprovalRejected):
        service.consume(approval_id, auth_request, "policy-v1")

    event_outcomes = [
        json.loads(line)["outcome"] for line in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert event_outcomes == ["denied", "approval_granted", "allowed", "denied"]


def test_expired_human_approval_is_rejected(tmp_path: Path, monkeypatch) -> None:
    import core.control_plane.approval as approval_module
    from core.control_plane.approval import ApprovalRejected, HumanApprovalService

    service = HumanApprovalService(JsonlAuditSink(tmp_path / "events.jsonl"), ttl_seconds=1)
    auth_request = request()
    monkeypatch.setattr(approval_module.time, "monotonic", lambda: 10.0)
    approval_id = service.issue(auth_request, "policy-v1")
    monkeypatch.setattr(approval_module.time, "monotonic", lambda: 12.0)

    with pytest.raises(ApprovalRejected):
        service.approve(approval_id, "local-service", "req-approve")
