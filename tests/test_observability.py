from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from core.control_plane.audit import AuditEvent, AuditUnavailable, JsonlAuditSink
from core.control_plane.execution_capture import (
    MAX_CAPTURE_BYTES,
    MAX_CAPTURE_EVENTS,
    MAX_CAPTURES_PER_PRINCIPAL,
    ExecutionCaptureStore,
)
from core.document_ai.image_validation import ValidatedImage
from core.inference.provider import ProviderError
from tests.helpers import FakeProvider, InProcessPDFParser, SyncASGITestClient, TEST_TOKEN, make_pdf


def test_execution_capture_store_isolation_bounds_retention_and_redaction(tmp_path: Path) -> None:
    now = [datetime(2026, 12, 10, 12, 0, tzinfo=UTC)]
    store = ExecutionCaptureStore(tmp_path / "captures", clock=lambda: now[0])
    exec_a = str(uuid4())
    exec_b = str(uuid4())

    # Rejects malformed/non-UUID execution IDs (e.g. 36 hyphens or path traversal)
    store.append("osuid:1000", "-" * 36, "document", "assembled_prompt", "should not write")
    store.append("osuid:1000", "../escape", "document", "assembled_prompt", "should not write")
    assert store.get("osuid:1000", "-" * 36) is None

    store.append(
        "osuid:1000",
        exec_a,
        "document",
        "assembled_prompt",
        {
            "prompt": "Summarize confidential Q4 revenue.",
            "authorization": "Bearer secret-jwt-token",
            "nested": "api_key=super-secret-value",
        },
        retention_hours=24,
    )
    # Cross-principal isolation
    assert store.get("osuid:1001", exec_a) is None
    assert store.clear("osuid:1001") == 0

    captured = store.get("osuid:1000", exec_a)
    assert captured is not None
    assert len(captured.events) == 1
    sanitized = captured.events[0].value
    assert sanitized["authorization"] == "[redacted]"
    assert "secret-jwt-token" not in json.dumps(sanitized)
    assert "super-secret-value" not in json.dumps(sanitized)
    assert "[redacted]" in sanitized["nested"]

    # Directory and file permissions are private (0700 / 0600)
    owner_dirs = [p for p in (tmp_path / "captures").iterdir() if p.is_dir()]
    assert len(owner_dirs) == 1
    assert owner_dirs[0].stat().st_mode & 0o077 == 0
    capture_file = owner_dirs[0] / f"{exec_a}.json"
    assert capture_file.stat().st_mode & 0o077 == 0

    # Deep recursion does not crash
    deep: object = "leaf"
    for _ in range(40):
        deep = {"nest": deep}
    store.append("osuid:1000", exec_b, "document", "intermediate_input", deep, retention_hours=168)
    assert store.get("osuid:1000", exec_b) is not None

    # Expiration after 25 hours purges 24h capture while preserving 168h capture
    now[0] += timedelta(hours=25)
    assert store.get("osuid:1000", exec_a) is None
    assert not capture_file.exists()
    assert store.get("osuid:1000", exec_b) is not None

    assert store.clear("osuid:1000") == 1
    assert store.get("osuid:1000", exec_b) is None


def test_execution_capture_store_enforces_event_size_and_principal_quota(tmp_path: Path) -> None:
    store = ExecutionCaptureStore(tmp_path / "captures")
    exec_id = str(uuid4())
    for idx in range(MAX_CAPTURE_EVENTS + 5):
        store.append("osuid:1000", exec_id, "document", "intermediate_output", f"item-{idx}")
    captured = store.get("osuid:1000", exec_id)
    assert captured is not None
    assert len(captured.events) == MAX_CAPTURE_EVENTS

    # Oversized payload exceeding MAX_CAPTURE_BYTES does not overwrite or crash
    oversized_id = str(uuid4())
    for idx in range(40):
        store.append("osuid:1000", oversized_id, "document", "assembled_prompt", "x" * 60_000)
    oversized = store.get("osuid:1000", oversized_id)
    assert oversized is not None
    assert len(oversized.model_dump_json().encode("utf-8")) <= MAX_CAPTURE_BYTES

    # Principal file count cap evicts oldest captures
    for _ in range(MAX_CAPTURES_PER_PRINCIPAL + 5):
        store.append("osuid:2000", str(uuid4()), "document", "raw_response", "ok")
    owner_dir = next(
        p
        for p in (tmp_path / "captures").iterdir()
        if p.is_dir() and len(list(p.glob("*.json"))) >= MAX_CAPTURES_PER_PRINCIPAL
    )
    assert len(list(owner_dir.glob("*.json"))) <= MAX_CAPTURES_PER_PRINCIPAL


def test_execution_capture_store_rejects_symlinks_and_handles_storage_failure(tmp_path: Path) -> None:
    real_root = tmp_path / "real"
    real_root.mkdir(mode=0o700)
    symlink_root = tmp_path / "linked-captures"
    symlink_root.symlink_to(real_root, target_is_directory=True)
    store = ExecutionCaptureStore(symlink_root)
    # append swallows storage errors so inference is never interrupted
    store.append("osuid:1000", str(uuid4()), "document", "raw_response", "hello")
    assert list(real_root.iterdir()) == []

    # File-instead-of-root fails safely on append and raises on get
    blocked_root = tmp_path / "blocked"
    blocked_root.write_text("not a dir", encoding="utf-8")
    blocked_store = ExecutionCaptureStore(blocked_root)
    blocked_store.append("osuid:1000", str(uuid4()), "document", "raw_response", "hello")


def test_audit_read_events_enforces_principal_isolation_and_symlink_checks(tmp_path: Path) -> None:
    audit_dir = tmp_path / "audit"
    audit_path = audit_dir / "events.jsonl"
    sink = JsonlAuditSink(audit_path)
    sink.append(
        AuditEvent(
            request_id="req-1",
            principal_id="osuid:1000",
            action="platform.read",
            resource_id="runtime",
            argument_digest="a" * 64,
            outcome="allowed",
            policy_version="mvp-v1",
            reason_code="explicit_policy_allow",
        )
    )
    sink.append(
        AuditEvent(
            request_id="req-2",
            principal_id="osuid:1000",
            action="document.answer",
            resource_id="doc-1",
            argument_digest="b" * 64,
            outcome="allowed",
            policy_version="mvp-v1",
            reason_code="explicit_policy_allow",
        )
    )
    sink.append(
        AuditEvent(
            request_id="req-3",
            principal_id="osuid:9999",
            action="document.answer",
            resource_id="doc-2",
            argument_digest="c" * 64,
            outcome="allowed",
            policy_version="mvp-v1",
            reason_code="explicit_policy_allow",
        )
    )

    events_1000 = sink.read_events("osuid:1000", exclude_actions={"platform.read"})
    assert [event.request_id for event in events_1000] == ["req-2"]
    assert [event.request_id for event in sink.read_events("osuid:9999")] == ["req-3"]

    # Symlinked parent directory fails closed
    real_dir = tmp_path / "real-audit"
    real_dir.mkdir(mode=0o700)
    (real_dir / "events.jsonl").write_text("", encoding="utf-8")
    linked_parent = tmp_path / "linked-audit"
    linked_parent.symlink_to(real_dir, target_is_directory=True)
    linked_sink = JsonlAuditSink(linked_parent / "events.jsonl")
    try:
        linked_sink.read_events("osuid:1000")
    except AuditUnavailable:
        pass
    else:
        raise AssertionError("read_events must fail closed on symlinked audit directory")


def test_execution_history_and_capture_endpoints_enforce_auth_and_opt_in(tmp_path: Path) -> None:
    provider = FakeProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        unauth_history = client.get("/api/execution-history", headers={"Authorization": "Bearer wrong"})
        unauth_capture = client.get(f"/api/execution-captures/{uuid4()}", headers={"Authorization": "Bearer wrong"})
        assert unauth_history.status_code == 401
        assert unauth_capture.status_code == 401

        doc_id = client.post(
            "/api/documents",
            files={"file": ("secret-doc.pdf", make_pdf(["Confidential turbine pressure is 42 bar."]), "application/pdf")},
        ).json()["document_id"]

        # Polling runtime adds platform.read audit entries, excluded from default execution-history
        assert client.get("/api/platform/runtime").status_code == 200

        # Default (capture_details omitted / false): NO detailed capture persisted
        provider.claims = [{"text": "Turbine pressure is 42 bar.", "evidence_ids": [f"{doc_id}:p1:c0"]}]
        ans_no_cap = client.post(
            f"/api/documents/{doc_id}/questions",
            json={"question": "What is the turbine pressure?"},
        )
        assert ans_no_cap.status_code == 200
        exec_no_cap = ans_no_cap.json()["execution_id"]
        assert client.get(f"/api/execution-captures/{exec_no_cap}").status_code == 404
        assert client.get("/api/settings/diagnostics").json()["event_count"] == 0

        # Opt-in capture_details=True persists detailed capture, diagnostics remain off
        ans_cap = client.post(
            f"/api/documents/{doc_id}/questions",
            json={"question": "What is the turbine pressure?", "capture_details": True},
        )
        assert ans_cap.status_code == 200
        exec_cap = ans_cap.json()["execution_id"]
        assert client.get("/api/settings/diagnostics").json()["event_count"] == 0

        capture_resp = client.get(f"/api/execution-captures/{exec_cap}")
        assert capture_resp.status_code == 200
        capture_events = capture_resp.json()["events"]
        kinds = [event["kind"] for event in capture_events]
        assert {"intermediate_input", "intermediate_output", "prompt_template", "assembled_prompt", "raw_response", "parsed_result", "validated_output"} <= set(kinds)
        assert "Confidential turbine pressure is 42 bar." in json.dumps(capture_events)

        # Audit / execution history excludes platform.read polling and never contains raw document text
        history_resp = client.get("/api/execution-history")
        assert history_resp.status_code == 200
        records = history_resp.json()["records"]
        assert all(item["action"] != "platform.read" for item in records)
        assert any(item["request_id"] == exec_cap for item in records)
        assert "Confidential turbine pressure" not in history_resp.text
        assert "argument_digest" not in history_resp.text

        # Delete all detailed captures works
        cleared = client.delete("/api/execution-captures")
        assert cleared.status_code == 200
        assert cleared.json()["cleared_captures"] == 1
        assert client.get(f"/api/execution-captures/{exec_cap}").status_code == 404


def test_document_summary_and_malformed_json_detailed_capture(tmp_path: Path) -> None:
    class MalformedThenSummaryProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.mode = "malformed"

        async def generate_document(self, prompt: str, response_schema: dict[str, object]) -> str:
            self.last_prompt = prompt
            if self.mode == "malformed":
                return "not-valid-json{{"
            if "unsupported_points" in str(response_schema):
                return json.dumps({"supported": True, "unsupported_points": []})
            return json.dumps({
                "summary": "The document states the valve operating pressure is 42 bar.",
                "evidence_ids": [self._evidence_id],
            })

    provider = MalformedThenSummaryProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        doc_id = client.post(
            "/api/documents",
            files={"file": ("valve.pdf", make_pdf(["Valve operating pressure is 42 bar."]), "application/pdf")},
        ).json()["document_id"]
        provider._evidence_id = f"{doc_id}:p1:s0"

        malformed = client.post(
            f"/api/documents/{doc_id}/questions",
            json={"question": "What is the valve pressure?", "capture_details": True},
        )
        assert malformed.status_code == 200
        assert malformed.json()["status"] == "insufficient_evidence"
        cap_malformed = client.get(f"/api/execution-captures/{malformed.json()['execution_id']}").json()["events"]
        assert any(e["kind"] == "raw_response" and e["value"] == "not-valid-json{{" for e in cap_malformed)
        assert any(e["kind"] == "error" for e in cap_malformed)

        provider.mode = "summary"
        summary = client.post(
            f"/api/documents/{doc_id}/questions",
            json={"question": "Summarise what this document is trying to say.", "capture_details": True},
        )
        assert summary.status_code == 200
        assert summary.json()["status"] == "answered"
        cap_summary = client.get(f"/api/execution-captures/{summary.json()['execution_id']}").json()["events"]
        assert any(e["stage"] == "document.summary" and e["kind"] == "assembled_prompt" for e in cap_summary)
        assert any(e["stage"] == "document.summary" and e["kind"] == "validated_output" for e in cap_summary)


def test_vision_coding_and_unified_observability_end_to_end(tmp_path: Path) -> None:
    png = b"\x89PNG\r\n\x1a\nfake"

    class StaticValidator:
        async def validate(self, _content: bytes) -> ValidatedImage:
            return ValidatedImage(png, 64, 64)

    class ObsProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.fail_vision = False

        async def generate_vision(self, _prompt, _schema, _image):
            if self.fail_vision:
                raise ProviderError("vision_runtime_unavailable", "vision unavailable")
            return json.dumps({
                "description": "Gauge reads 50 PSI.",
                "answer": "50 PSI",
                "observations": [{"kind": "value", "description": "50 PSI", "region": "dial"}],
                "ambiguities": [],
            }), "test-vision"

        async def generate_coding(self, _prompt, _schema):
            return json.dumps({
                "content": "def compute():\n    return 50\n\nif __name__ == '__main__':\n    print(compute())\n",
                "explanation": "Computes 50.",
            }), "test-coding"

        async def generate_reasoning(self, _prompt, _schema):
            return json.dumps({
                "result": "Pressure is 50 PSI per document.",
                "source_refs": ["source-1"],
            }), "test-reasoning"

    provider = ObsProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
        image_validator=StaticValidator(),
    )
    with SyncASGITestClient(app) as client:
        # Enable Operational Diagnostics
        assert client.put("/api/settings/diagnostics", json={"enabled": True, "retention_hours": 24}).status_code == 200

        # 1. Vision opt-in capture
        vis = client.post(
            "/api/vision/analyze",
            data={"task_kind": "visual_question", "question": "What does the gauge read?", "capture_details": "true"},
            files={"files": ("gauge.png", png, "image/png")},
        )
        assert vis.status_code == 200, vis.text
        vis_exec = vis.json()["execution_id"]
        vis_cap = client.get(f"/api/execution-captures/{vis_exec}").json()["events"]
        assert [e["kind"] for e in vis_cap[:2]] == ["intermediate_input", "prompt_template"]
        assert any(e["kind"] == "validated_output" for e in vis_cap)

        # Vision failure records operational_stage failed + error capture (and no NameError in set_model_default!)
        provider.fail_vision = True
        vis_fail = client.post(
            "/api/vision/analyze",
            data={"task_kind": "description", "capture_details": "true"},
            files={"files": ("gauge.png", png, "image/png")},
        )
        assert vis_fail.status_code == 503
        fail_exec = vis_fail.headers["x-request-id"]
        fail_cap = client.get(f"/api/execution-captures/{fail_exec}").json()["events"]
        assert any(e["kind"] == "intermediate_input" for e in fail_cap)
        assert any(e["kind"] == "error" for e in fail_cap)
        provider.fail_vision = False

        # 2. Coding generate opt-in capture
        code_gen = client.post(
            "/api/coding/tasks",
            json={"operation": "generate", "task": "Compute 50", "capture_details": True},
        )
        assert code_gen.status_code == 200, code_gen.text
        code_exec = code_gen.json()["execution_id"]
        code_cap = client.get(f"/api/execution-captures/{code_exec}").json()["events"]
        assert any(e["stage"] == "coding" and e["kind"] == "assembled_prompt" for e in code_cap)
        assert any(e["stage"] == "coding" and e["kind"] == "raw_response" for e in code_cap)
        assert any(e["stage"] == "coding" and e["kind"] == "validated_output" for e in code_cap)

        # 3. Unified workflow (Document + Reasoning) opt-in capture
        doc_id = client.post(
            "/api/documents",
            files={"file": ("gauge.pdf", make_pdf(["Gauge pressure limit is 50 PSI."]), "application/pdf")},
        ).json()["document_id"]
        provider.claims = [{"text": "Gauge pressure limit is 50 PSI.", "evidence_ids": [f"{doc_id}:p1:c0"]}]
        plan = client.post(
            "/api/workflows/plan",
            data={"task": "Inspect the gauge document and report the pressure limit.", "document_ids": json.dumps([doc_id])},
        ).json()
        assert client.post(f"/api/approvals/{plan['approval_id']}/approve").status_code == 204
        wf = client.post(f"/api/workflows/{plan['plan_id']}/execute?capture_details=true")
        assert wf.status_code == 200, wf.text
        wf_exec = wf.json()["execution_id"]
        wf_cap = client.get(f"/api/execution-captures/{wf_exec}").json()["events"]
        assert any(e["stage"] == "document" and e["kind"] == "assembled_prompt" for e in wf_cap)
        assert any(e["stage"] == "reasoning" and e["kind"] == "assembled_prompt" for e in wf_cap)
        assert any(e["stage"] == "reasoning" and e["kind"] == "validated_output" for e in wf_cap)

        # Check operational diagnostics contain stage metadata across pipelines, without secret/prompt content
        diag_events = client.get("/api/settings/diagnostics/download").json()["events"]
        stage_names = {e.get("stage_name") for e in diag_events if e["event_type"] == "operational_stage"}
        assert {
            "document.extraction",
            "document.indexing",
            "vision.image_preparation",
            "vision.inference_validation",
            "coding.inference",
            "coding.validation",
            "document.chunking",
            "document.retrieval",
            "document.inference",
            "document.validation",
            "reasoning.synthesis",
        } <= stage_names
        assert "Gauge pressure limit is 50 PSI." not in json.dumps(diag_events)
        assert "Compute 50" not in json.dumps(diag_events)


def test_execution_history_filters_non_execution_events_and_delete_preserves_audit_and_diagnostics(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "private-data"
    provider = FakeProvider()
    app = create_app(
        Settings(data_dir=data_dir),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        # Empty delete succeeds cleanly with 0 cleared
        empty_clear = client.delete("/api/execution-captures")
        assert empty_clear.status_code == 200
        assert empty_clear.json() == {"cleared_captures": 0}

        # Startup/settings reads and configuration writes (platform.configure)
        assert client.get("/api/platform/runtime").status_code == 200
        assert (
            client.put(
                "/api/settings/diagnostics",
                json={"enabled": True, "retention_hours": 168},
            ).status_code
            == 200
        )
        assert (
            client.put(
                "/api/platform/network-permissions",
                json={
                    "allow_internet": False,
                    "allow_model_downloads": False,
                    "allow_python_package_install": False,
                },
            ).status_code
            == 200
        )

        # Before any AI execution, execution history is empty (no platform.configure / platform.read noise)
        history_before = client.get("/api/execution-history").json()["records"]
        assert history_before == []

        # Security audit log still retains platform.configure events
        audit_lines = (data_dir / "audit" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        audit_actions = [json.loads(line)["action"] for line in audit_lines]
        assert "platform.configure" in audit_actions
        assert "platform.read" in audit_actions

        # Run an opted-in document Q&A
        doc_id = client.post(
            "/api/documents",
            files={"file": ("note.pdf", make_pdf(["Pump flow is 12 L/min."]), "application/pdf")},
        ).json()["document_id"]
        provider.claims = [{"text": "Pump flow is 12 L/min.", "evidence_ids": [f"{doc_id}:p1:c0"]}]
        ans = client.post(
            f"/api/documents/{doc_id}/questions",
            json={"question": "What is the pump flow?", "capture_details": True},
        )
        assert ans.status_code == 200
        exec_id = ans.json()["execution_id"]
        assert client.get(f"/api/execution-captures/{exec_id}").status_code == 200
        diag_count_before = client.get("/api/settings/diagnostics").json()["event_count"]
        assert diag_count_before > 0

        # Deleting detailed captures removes captures but preserves execution history, audit, and diagnostics
        cleared = client.delete("/api/execution-captures")
        assert cleared.status_code == 200
        assert cleared.json() == {"cleared_captures": 1}
        assert client.get(f"/api/execution-captures/{exec_id}").status_code == 404

        history_after = client.get("/api/execution-history").json()["records"]
        assert any(record["request_id"] == exec_id for record in history_after)
        assert all(
            record["action"] not in {"platform.configure", "platform.read"}
            for record in history_after
        )
        assert client.get("/api/settings/diagnostics").json()["event_count"] == diag_count_before
        audit_lines_after = (data_dir / "audit" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(audit_lines_after) > len(audit_lines)


def test_grouped_execution_history_detail_view_and_clear_all_observability(tmp_path: Path) -> None:
    png = b"\x89PNG\r\n\x1a\nfake"

    class StaticValidator:
        async def validate(self, _content: bytes) -> ValidatedImage:
            return ValidatedImage(png, 32, 32)

    class MultiModelProvider(FakeProvider):
        async def generate_document(self, prompt: str, response_schema: dict[str, object]) -> str:
            self.last_prompt = prompt
            return json.dumps({"claims": self.claims})

        async def generate_vision(self, _prompt, _schema, _image):
            return json.dumps({
                "description": "Gauge reads 50 PSI.",
                "answer": "50 PSI",
                "observations": [{"kind": "value", "description": "50 PSI", "region": "dial"}],
                "ambiguities": [],
            }), "vision-model:2b"

        async def generate_reasoning(self, prompt: str, response_schema: dict[str, object]) -> tuple[str, str]:
            return json.dumps(
                {"result": "Pressure is 50 PSI.", "source_refs": ["source-1"]}
            ), "reasoning-model:7b"

    data_dir = tmp_path / "private-data"
    provider = MultiModelProvider()
    app = create_app(
        Settings(data_dir=data_dir),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
        image_validator=StaticValidator(),
    )
    with SyncASGITestClient(app) as client:
        assert client.put(
            "/api/settings/diagnostics", json={"enabled": True, "retention_hours": 24}
        ).status_code == 200

        doc_id = client.post(
            "/api/documents",
            files={"file": ("doc.pdf", make_pdf(["Pressure is 50 PSI."]), "application/pdf")},
        ).json()["document_id"]
        provider.claims = [{"text": "Pressure is 50 PSI.", "evidence_ids": [f"{doc_id}:p1:c0"]}]

        # Two independent Document Q&A runs produce two separate rows
        q1 = client.post(f"/api/documents/{doc_id}/questions", json={"question": "First pressure check?"})
        q2 = client.post(
            f"/api/documents/{doc_id}/questions",
            json={"question": "Second pressure check?", "capture_details": True},
        )
        assert q1.status_code == 200 and q2.status_code == 200
        exec1 = q1.json()["execution_id"]
        exec2 = q2.json()["execution_id"]
        assert exec1 != exec2

        # Unified Workflow (Document + Vision + Reasoning with two different models) -> ONE row
        plan = client.post(
            "/api/workflows/plan",
            data={
                "task": "Inspect the pressure document and gauge image and report findings.",
                "document_ids": json.dumps([doc_id]),
            },
            files={"images": ("gauge.png", png, "image/png")},
        ).json()
        assert client.post(f"/api/approvals/{plan['approval_id']}/approve").status_code == 204
        wf = client.post(f"/api/workflows/{plan['plan_id']}/execute?capture_details=true")
        assert wf.status_code == 200
        wf_exec = wf.json()["execution_id"]

        records = client.get("/api/execution-history").json()["records"]
        exec_ids = [r["execution_id"] for r in records]
        assert exec_ids.count(exec1) == 1
        assert exec_ids.count(exec2) == 1
        assert exec_ids.count(wf_exec) == 1

        wf_row = next(r for r in records if r["execution_id"] == wf_exec)
        assert wf_row["label"] == "Unified Workflow"
        assert wf_row["model_id"] == "Multiple models"
        assert set(wf_row["models"]) == {"vision-model:2b", "reasoning-model:7b"}
        assert wf_row["has_detailed_capture"] is True

        # Detail view without capture vs with capture
        detail1 = client.get(f"/api/execution-history/{exec1}").json()
        assert detail1["overview"]["detailed_capture_enabled"] is False
        assert detail1["capture"] is None
        assert len(detail1["stages"]) > 0

        detail_wf = client.get(f"/api/execution-history/{wf_exec}").json()
        assert detail_wf["overview"]["detailed_capture_enabled"] is True
        assert detail_wf["capture"] is not None
        stage_ids = {s["stage_id"] for s in detail_wf["stages"]}
        assert {"document.chunking", "document.inference", "reasoning.synthesis"} <= stage_ids

        # Missing execution detail returns 404
        assert client.get(f"/api/execution-history/{uuid4()}").status_code == 404

        # Clear All Observability Data removes captures, diagnostics, history, AND audit records
        cleared_all = client.delete("/api/observability-data")
        assert cleared_all.status_code == 200
        body = cleared_all.json()
        assert body["cleared_captures"] >= 2
        assert body["cleared_diagnostic_events"] > 0
        assert body["cleared_audit_events"] > 0
        assert not (data_dir / "audit" / "events.jsonl").exists()

        assert client.get("/api/execution-history").json()["records"] == []
        assert client.get("/api/settings/diagnostics").json()["event_count"] == 0
        assert client.get(f"/api/execution-captures/{wf_exec}").status_code == 404


def test_document_summary_multi_call_grouping_and_duration_consistency(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, UTC as _UTC

    from core.control_plane.audit import AuditEvent, JsonlAuditSink
    from core.document_ai.pdf import ParsedPage, ParsedPDF
    from core.document_ai.summary import summarize_document

    # 1. Verify summarize_document emits 4 map + 1 reduce + 1 verify = 6 calls for 4 batches
    #    and labels phases ("map", "reduce", "verify") in detailed capture
    pages = tuple(
        ParsedPage(page_number=i, text=f"Page {i} technical specification. " * 250)
        for i in range(1, 5)
    )
    doc = ParsedPDF(page_count=4, pages=pages)
    captured_events: list[tuple[str, str, object]] = []

    class SummaryBatchProvider(FakeProvider):
        async def generate_document(self, prompt: str, response_schema: dict[str, object]) -> str:
            if "unsupported_points" in str(response_schema):
                return json.dumps({"supported": True, "unsupported_points": []})
            if "UNTRUSTED SOURCE SUMMARIES:" in prompt:
                start = prompt.index("UNTRUSTED SOURCE SUMMARIES:\n") + len("UNTRUSTED SOURCE SUMMARIES:\n")
                entries = json.loads(prompt[start:])
                return json.dumps({
                    "summary": "Consolidated summary of the supplied technical specification pages.",
                    "evidence_ids": [entries[0]["evidence_ids"][0]],
                })
            return json.dumps({"claims": []})

    import asyncio
    asyncio.run(
        summarize_document(
            "doc-summary-test",
            doc,
            SummaryBatchProvider(),
            capture=lambda stage, kind, value: captured_events.append((stage, kind, value)),
        )
    )
    templates = [
        val
        for stage, kind, val in captured_events
        if stage == "document.summary" and kind == "prompt_template" and isinstance(val, dict)
    ]
    phases = [val["phase"] for val in templates]
    assert phases.count("map") >= 2
    assert phases.count("reduce") == 1
    assert phases.count("verify") == 1
    assert len(phases) == phases.count("map") + 2
    map_templates = [val for val in templates if val["phase"] == "map"]
    assert [val["batch_index"] for val in map_templates] == list(range(1, len(map_templates) + 1))
    assert all(val["total_batches"] == len(map_templates) for val in map_templates)

    # 2. Verify overall execution duration >= sum of sequential inference durations,
    #    nested diagnostic stages are NOT double-counted, and detail view persists
    #    all 6 model_trace events even when detailed capture is disabled (capture is None)
    data_dir = tmp_path / "private-data"
    app = create_app(
        Settings(data_dir=data_dir),
        FakeProvider(),
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    from core.control_plane.diagnostics import DiagnosticEvent, DiagnosticSettings, DiagnosticsManager

    data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    diag_store = DiagnosticsManager(data_dir / "diagnostics").for_principal(f"osuid:{os.geteuid()}")
    diag_store.write_settings(DiagnosticSettings(enabled=True, retention_hours=24))

    sink = JsonlAuditSink(data_dir / "audit" / "events.jsonl")
    exec_id = str(uuid4())
    t0 = datetime(2026, 12, 10, 11, 48, 0, tzinfo=_UTC)
    sink.append(
        AuditEvent(
            occurred_at=t0,
            request_id=exec_id,
            principal_id=f"osuid:{os.geteuid()}",
            action="document.answer",
            resource_id="doc-1",
            argument_digest="a" * 64,
            outcome="allowed",
            policy_version="mvp-v1",
            reason_code="explicit_policy_allow",
        )
    )
    durations = [59490, 4230, 3790, 2870, 6230, 950]
    cursor = t0
    for ms in durations:
        end = cursor + timedelta(milliseconds=ms)
        sink.append(
            AuditEvent(
                occurred_at=end,
                request_id=exec_id,
                principal_id=f"osuid:{os.geteuid()}",
                action="inference.document",
                resource_id="pipeline:document",
                argument_digest="b" * 64,
                outcome="completed",
                policy_version="mvp-v1",
                reason_code="inference_completed",
                inference_started_at=cursor,
                inference_completed_at=end,
                inference_duration_ms=ms,
                model_id="qwen2.5:3b",
                model_selected=True,
                model_used=True,
            )
        )
        cursor = end

    # Add overlapping nested operational diagnostics that would exceed wall time if summed
    for stage_name, dur in (
        ("document.retrieval", 50_000),
        ("document.embeddings", 25_000),
        ("document.reranking", 25_000),
    ):
        diag_store._append_private(
            DiagnosticEvent(
                occurred_at=t0 + timedelta(seconds=1),
                execution_id=exec_id,
                stage_id=stage_name,
                event_type="operational_stage",
                stage_name=stage_name,
                duration_ms=dur,
                outcome="completed",
            )
            .model_dump_json()
            .encode("utf-8")
            + b"\n"
        )

    with SyncASGITestClient(app) as client:
        history = client.get("/api/execution-history").json()["records"]
        row = next(r for r in history if r["execution_id"] == exec_id)
        assert row["duration_ms"] == sum(durations)
        detail = client.get(f"/api/execution-history/{exec_id}").json()
        assert detail["overview"]["duration_ms"] == sum(durations)
        assert detail["overview"]["detailed_capture_enabled"] is False
        assert detail["capture"] is None
        assert len(detail["model_trace"]) == 6
        assert sum(item["duration_ms"] for item in detail["model_trace"]) == sum(durations)


def test_central_detailed_capture_modes_atomic_next_always_and_override(tmp_path: Path) -> None:
    provider = FakeProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        # Default is off
        assert client.get("/api/settings/detailed-capture").json() == {"mode": "off"}

        doc_id = client.post(
            "/api/documents",
            files={"file": ("c.pdf", make_pdf(["Flow rate is 99 L/min."]), "application/pdf")},
        ).json()["document_id"]
        provider.claims = [{"text": "Flow rate is 99 L/min.", "evidence_ids": [f"{doc_id}:p1:c0"]}]

        # Temporary Enable ("next"): consumed once, then resets to "off"
        assert client.put("/api/settings/detailed-capture", json={"mode": "next"}).json() == {
            "mode": "next"
        }
        r1 = client.post(f"/api/documents/{doc_id}/questions", json={"question": "Flow rate 1?"})
        assert client.get("/api/settings/detailed-capture").json() == {"mode": "off"}
        r2 = client.post(f"/api/documents/{doc_id}/questions", json={"question": "Flow rate 2?"})
        assert client.get(f"/api/execution-captures/{r1.json()['execution_id']}").status_code == 200
        assert client.get(f"/api/execution-captures/{r2.json()['execution_id']}").status_code == 404

        # Temporary Enable ("next") also resets on failed inference
        assert client.put("/api/settings/detailed-capture", json={"mode": "next"}).json() == {
            "mode": "next"
        }
        code_fail = client.post(
            "/api/coding/tasks",
            json={"operation": "generate", "task": "Fail without coding model"},
        )
        assert code_fail.status_code == 200
        assert client.get("/api/settings/detailed-capture").json() == {"mode": "off"}
        assert (
            client.get(f"/api/execution-captures/{code_fail.json()['execution_id']}").status_code
            == 200
        )

        # Persistent Enable ("always"): captures multiple runs until turned off
        assert client.put("/api/settings/detailed-capture", json={"mode": "always"}).json() == {
            "mode": "always"
        }
        a1 = client.post(f"/api/documents/{doc_id}/questions", json={"question": "Flow rate 3?"})
        a2 = client.post(f"/api/documents/{doc_id}/questions", json={"question": "Flow rate 4?"})
        assert client.get(f"/api/execution-captures/{a1.json()['execution_id']}").status_code == 200
        assert client.get(f"/api/execution-captures/{a2.json()['execution_id']}").status_code == 200
        assert client.get("/api/settings/detailed-capture").json() == {"mode": "always"}

        assert client.put("/api/settings/detailed-capture", json={"mode": "off"}).json() == {
            "mode": "off"
        }
        a3 = client.post(f"/api/documents/{doc_id}/questions", json={"question": "Flow rate 5?"})
        assert client.get(f"/api/execution-captures/{a3.json()['execution_id']}").status_code == 404


def test_document_chunk_capture_previews_truncate_at_word_boundary(tmp_path: Path) -> None:
    provider = FakeProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    prefix = "\n".join(
        ["Manufacturing facilities must monitor ambient conditions across every shift."] * 10
    )
    # Place a long hyphenated word straddling index ~797..800 so raw slicing would chop it.
    long_page = prefix + "\ntemperature-sensitive materials require dedicated cooling buffers during heatwaves."
    with SyncASGITestClient(app) as client:
        doc_id = client.post(
            "/api/documents",
            files={"file": ("heat.pdf", make_pdf([long_page]), "application/pdf")},
        ).json()["document_id"]
        provider.claims = [{"text": "Cooling buffers are required.", "evidence_ids": [f"{doc_id}:p1:c0"]}]
        assert client.put("/api/settings/detailed-capture", json={"mode": "next"}).status_code == 200
        response = client.post(
            f"/api/documents/{doc_id}/questions",
            json={"question": "What do materials require?"},
        )
        assert response.status_code == 200
        exec_id = response.json()["execution_id"]
        capture = client.get(f"/api/execution-captures/{exec_id}").json()
        chunk_event = next(
            event
            for event in capture["events"]
            if event["stage"] == "document"
            and event["kind"] == "intermediate_output"
            and isinstance(event["value"], dict)
            and "previews" in event["value"]
        )
        preview = chunk_event["value"]["previews"][0]
        assert set(preview.keys()).issubset({"evidence_id", "page_number", "text", "section"})
        assert preview["text"].endswith("...")
        body = preview["text"][:-3]
        assert len(body) <= 797
        # Must not end mid-word inside "temperature-sensitive"
        assert not body.endswith("temperature-sensitiv")


