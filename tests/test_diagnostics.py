from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from core.control_plane.diagnostics import DiagnosticSettings, DiagnosticsManager


def _record(store, execution_id: str = "execution-1", reference: str = "source-1") -> None:
    store.record_source_references(
        execution_id=execution_id,
        stage_id="stage-2",
        document_citation_ids=["4225443a-6523-4830-993e-f83a0665ddaf:p1:c0"],
        allowed_source_ids=["source-1"],
        model_returned_source_refs=[reference],
        normalized_references=["source-1"],
        validation_outcome="rejected",
        rejection_reason="unknown_or_malformed_reference",
    )


def test_diagnostics_are_off_by_default_and_owner_scoped(tmp_path) -> None:
    manager = DiagnosticsManager(tmp_path / "diagnostics")
    owner = manager.for_principal("osuid:1000")
    other = manager.for_principal("osuid:1001")

    _record(owner)
    assert owner.event_count() == 0
    owner.write_settings(DiagnosticSettings(enabled=True, retention_hours=24))
    _record(owner)

    assert owner.event_count() == 1
    assert other.event_count() == 0
    assert owner.directory != other.directory
    assert owner.directory.stat().st_mode & 0o077 == 0
    assert owner.events_path.stat().st_mode & 0o077 == 0


def test_diagnostics_redact_non_reference_text(tmp_path) -> None:
    store = DiagnosticsManager(tmp_path / "diagnostics").for_principal("osuid:1000")
    store.write_settings(DiagnosticSettings(enabled=True, retention_hours=24))
    store.record_source_references(
        execution_id="execution-private",
        stage_id="stage-2",
        document_citation_ids=["Jane Doe 555-0100"],
        allowed_source_ids=["source-1"],
        model_returned_source_refs=["source-1 Jane Doe 555-0100"],
        normalized_references=["source-1"],
        validation_outcome="rejected",
        rejection_reason="unknown_or_malformed_reference",
    )

    payload = store.download_bytes()
    event = json.loads(payload)
    assert "Jane Doe" not in payload.decode()
    assert "555-0100" not in payload.decode()
    assert event["document_citation_ids"] == ["[redacted]"]
    assert event["model_returned_source_refs"] == ["[redacted]"]
    assert event["allowed_source_ids"] == ["source-1"]


def test_diagnostics_preserve_unknown_reference_identifiers_and_redact_sensitive_text(
    tmp_path,
) -> None:
    store = DiagnosticsManager(tmp_path / "diagnostics").for_principal("osuid:1000")
    store.write_settings(DiagnosticSettings(enabled=True, retention_hours=24))
    store.record_source_references(
        execution_id="execution-1dc056dd-6dd0-4672-9b7c-6855e69c8b6b",
        stage_id="reasoning",
        document_citation_ids=["4225443a-6523-4830-993e-f83a0665ddaf:p1:c0"],
        allowed_source_ids=["source-1", "source-2", "source-3"],
        model_returned_source_refs=["unknown-source-99", "bad#ref-A7"],
        normalized_references=[],
        validation_outcome="rejected",
        rejection_reason="unknown_or_malformed_reference",
    )
    event = json.loads(store.download_bytes())

    assert event["model_returned_source_refs"] == ["unknown-source-99", "bad#ref-A7"]
    assert event["allowed_source_ids"] == ["source-1", "source-2", "source-3"]

    store.record_source_references(
        execution_id="execution-sensitive",
        stage_id="reasoning",
        document_citation_ids=["Jane Doe's confidential medical report"],
        allowed_source_ids=["555-0100", "1234567890"],
        model_returned_source_refs=["Jane Doe 555-0100", "x" * 129],
        normalized_references=[],
        validation_outcome="rejected",
        rejection_reason="unknown_or_malformed_reference",
    )
    events = [json.loads(line) for line in store.download_bytes().splitlines()]
    sensitive = events[1]
    assert sensitive["document_citation_ids"] == ["[redacted]"]
    assert sensitive["allowed_source_ids"] == ["[redacted]", "[redacted]"]
    assert sensitive["model_returned_source_refs"] == ["[redacted]", "[redacted]"]
    assert "Jane Doe" not in store.download_bytes().decode()
    assert "555-0100" not in store.download_bytes().decode()


def test_diagnostics_enforce_selected_retention_period(tmp_path) -> None:
    now = [datetime(2026, 11, 28, tzinfo=UTC)]
    manager = DiagnosticsManager(tmp_path / "diagnostics", clock=lambda: now[0])
    store = manager.for_principal("osuid:1000")
    store.write_settings(DiagnosticSettings(enabled=True, retention_hours=24))
    _record(store, execution_id="recent")

    now[0] += timedelta(hours=25)
    _record(store, execution_id="new")
    events = [json.loads(line) for line in store.download_bytes().splitlines()]
    assert [event["execution_id"] for event in events] == ["new"]

    store.write_settings(DiagnosticSettings(enabled=True, retention_hours=168))
    _record(store, execution_id="week-window")
    assert store.event_count() == 2

    week_now = [datetime(2026, 11, 28, tzinfo=UTC)]
    week_store = DiagnosticsManager(
        tmp_path / "week-diagnostics", clock=lambda: week_now[0]
    ).for_principal("osuid:1000")
    week_store.write_settings(DiagnosticSettings(enabled=True, retention_hours=168))
    _record(week_store, execution_id="older-than-24-hours")
    week_now[0] += timedelta(hours=25)
    _record(week_store, execution_id="within-seven-days")
    assert week_store.event_count() == 2


def test_diagnostics_clear_removes_events_but_keeps_settings(tmp_path) -> None:
    store = DiagnosticsManager(tmp_path / "diagnostics").for_principal("osuid:1000")
    store.write_settings(DiagnosticSettings(enabled=True, retention_hours=168))
    _record(store)

    assert store.clear() == 1
    assert store.download_bytes() == b""
    assert store.read_settings().enabled is True


def test_stage_failure_event_is_opt_in_and_contains_only_safe_error_metadata(tmp_path) -> None:
    store = DiagnosticsManager(tmp_path / "diagnostics").for_principal("osuid:1000")
    store.record_stage_failure(
        execution_id="execution-1", stage_id="stage-2", failure_code="reasoning_failed"
    )
    assert store.download_bytes() == b""

    store.write_settings(DiagnosticSettings(enabled=True))
    store.record_stage_failure(
        execution_id="execution-1", stage_id="stage-2", failure_code="reasoning_failed"
    )
    event = json.loads(store.download_bytes())
    assert event["event_type"] == "stage_failure"
    assert event["execution_id"] == "execution-1"
    assert event["stage_id"] == "stage-2"
    assert event["failure_code"] == "reasoning_failed"
    assert event["validation_outcome"] is None
    assert "message" not in event


def test_document_answer_diagnostics_capture_validation_shape_without_claim_text(tmp_path) -> None:
    store = DiagnosticsManager(tmp_path / "diagnostics").for_principal("osuid:1000")
    store.write_settings(DiagnosticSettings(enabled=True))
    store.record_document_answer_validation(
        execution_id="execution-document-failure",
        stage_id="stage-1",
        evidence_ids=["4225443a-6523-4830-993e-f83a0665ddaf:p1:c0"],
        model_returned_source_refs=["unregistered-source-22"],
        normalized_references=[],
        model_output_shape="invalid_claim_structure",
        claim_count=1,
        claims_with_text=1,
        validation_outcome="rejected",
        rejection_reason="unknown_or_malformed_reference",
        failure_code="document_citation_invalid",
    )

    payload = store.download_bytes()
    event = json.loads(payload)
    assert event["event_type"] == "document_answer_validation"
    assert event["model_output_shape"] == "invalid_claim_structure"
    assert event["claim_count"] == event["claims_with_text"] == 1
    assert event["model_returned_source_refs"] == ["unregistered-source-22"]
    assert event["normalized_references"] == []
    assert "confidential claim wording" not in payload.decode()


def test_diagnostics_reject_symlinked_root(tmp_path) -> None:
    real_root = tmp_path / "real-diagnostics"
    real_root.mkdir(mode=0o700)
    redirected_root = tmp_path / "diagnostics"
    redirected_root.symlink_to(real_root, target_is_directory=True)
    store = DiagnosticsManager(redirected_root).for_principal("osuid:1000")

    try:
        store.write_settings(DiagnosticSettings(enabled=True))
    except OSError as exc:
        assert "unsafe" in str(exc)
    else:
        raise AssertionError("diagnostics must reject a symlinked root")

    assert list(real_root.iterdir()) == []
