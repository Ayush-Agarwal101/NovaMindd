from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path
from uuid import UUID

import pytest
from docx import Document
from pydantic import ValidationError

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from core.document_ai.pdf import ParsedPage, ParsedPDF, ParsedVisual
from core.document_ai.image_validation import ValidatedImage
from core.inference.provider import ProviderError
from core.retrieval.search import retrieve
from tests.helpers import (
    TEST_TOKEN,
    FakeProvider,
    InProcessPDFParser,
    SyncASGITestClient,
    make_pdf,
)

FRONTEND_ORIGIN = "http://127.0.0.1:5173"


def client_for(
    tmp_path: Path,
    provider: FakeProvider | None = None,
    *,
    tool_runner: object | None = None,
    **settings_overrides: object,
) -> SyncASGITestClient:
    settings = Settings(data_dir=tmp_path / "private-data", **settings_overrides)
    return SyncASGITestClient(
        create_app(
            settings,
            provider,
            api_token=TEST_TOKEN,
            pdf_parser=InProcessPDFParser(),
            tool_runner=tool_runner,
        )
    )


def test_health_is_local_api_status_and_has_request_id(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "sovereignai-api"}
    assert UUID(response.headers["x-request-id"])


def test_diagnostics_settings_are_authenticated_and_support_download_clear(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        denied = client.get(
            "/api/settings/diagnostics", headers={"Authorization": "Bearer invalid"}
        )
        initial = client.get("/api/settings/diagnostics")
        enabled = client.request(
            "PUT",
            "/api/settings/diagnostics",
            json={"enabled": True, "retention_hours": 168},
        )
        downloaded = client.get("/api/settings/diagnostics/download")
        cleared = client.delete("/api/settings/diagnostics")
        after_clear = client.get("/api/settings/diagnostics")

    assert denied.status_code == 401
    assert initial.status_code == 200
    assert initial.json() == {"enabled": False, "retention_hours": 24, "event_count": 0}
    assert enabled.status_code == 200
    assert enabled.json()["enabled"] is True
    assert enabled.json()["retention_hours"] == 168
    assert downloaded.status_code == 200
    assert downloaded.headers["content-type"].startswith("application/json")
    assert downloaded.json() == {"events": []}
    assert cleared.status_code == 200
    assert after_clear.json()["enabled"] is True
    assert after_clear.json()["event_count"] == 0


@pytest.mark.parametrize(
    ("output_format", "content_type", "signature"),
    [
        ("pdf", "application/pdf", b"%PDF-"),
        (
            "docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            b"PK",
        ),
    ],
)
def test_workspace_export_requires_approval_and_downloads_stored_report(
    tmp_path: Path, output_format: str, content_type: str, signature: bytes
) -> None:
    with client_for(tmp_path) as client:
        preview = client.post(
            "/api/exports/previews",
            json={
                "title": "Financial results",
                "content": "Subject: Northstar-Components.pdf\n\n## Findings\nRevenue rose 12%.\n\n"
                "| Metric | Value |\n| --- | --- |\n| Revenue | 12% |\n\n"
                "## Analysis\nNet profit margin decreased from 5.3% to 7.0%.\n\n"
                "## Source References\nNorthstar Components FY2025, page 4",
                "output_format": output_format,
            },
        )
        assert preview.status_code == 200, preview.text
        approval_id = preview.json()["approval_id"]
        denied = client.post(f"/api/exports/previews/{approval_id}/render")
        assert denied.status_code == 403
        assert denied.json()["error"]["code"] == "approval_invalid"

        approved = client.post(f"/api/approvals/{approval_id}/approve")
        assert approved.status_code == 204
        created = client.post(f"/api/exports/previews/{approval_id}/render")
        assert created.status_code == 200, created.text
        artifact = created.json()
        assert artifact["document_id"] is None
        assert artifact["format"] == output_format
        assert artifact["filename"] == f"Northstar-Components_Financial-results.{output_format}"
        downloaded = client.get(artifact["download_url"])
        provenance = client.get(f"/api/artifacts/{artifact['artifact_id']}/provenance")

    assert downloaded.status_code == 200
    assert downloaded.headers["content-type"].startswith(content_type)
    assert downloaded.content.startswith(signature)
    if output_format == "docx":
        exported_text = "\n".join(
            paragraph.text
            for paragraph in Document(BytesIO(downloaded.content)).paragraphs
        )
    else:
        exported_text = downloaded.content.decode("cp1252", errors="ignore")
    assert "Potential contradiction" in exported_text
    assert "Net profit margin" in exported_text
    assert provenance.status_code == 200
    assert provenance.json()["evidence_verification"] == "not_performed_by_export"


def test_host_and_unapproved_browser_origin_are_rejected(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        bad_host = client.get("/health", headers={"host": "evil.example"})
        bad_origin = client.get("/health", headers={"origin": "http://evil.example"})
        duplicate_origin = client.get(
            "/health",
            headers=[("origin", FRONTEND_ORIGIN), ("origin", "http://evil.example")],
        )
        good_origin = client.get("/health", headers={"origin": FRONTEND_ORIGIN})

    assert bad_host.status_code == 400
    assert bad_origin.status_code == 403
    assert bad_origin.json()["error"]["code"] == "origin_not_allowed"
    assert duplicate_origin.status_code == 403
    assert bad_origin.json()["error"]["request_id"] == bad_origin.headers["x-request-id"]
    assert good_origin.status_code == 200
    assert good_origin.headers["access-control-allow-origin"] == FRONTEND_ORIGIN


def test_authenticated_browser_can_preflight_live_settings_put(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        response = client.request(
            "OPTIONS",
            "/api/platform/network-permissions",
            headers={
                "Origin": FRONTEND_ORIGIN,
                "Access-Control-Request-Method": "PUT",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
    assert response.status_code == 200
    assert "PUT" in response.headers["access-control-allow-methods"]


def test_only_loopback_clients_and_origins_are_accepted(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "private-data")
    remote_app = create_app(settings)
    remote_client = SyncASGITestClient(remote_app, client=("192.0.2.10", 12345)).get("/health")
    with pytest.raises(ValidationError):
        Settings(data_dir=tmp_path / "private-data", frontend_origin="http://example.com")

    assert remote_client.status_code == 403
    assert remote_client.json()["error"]["code"] == "client_not_local"
    event = json.loads((settings.data_dir / "audit" / "events.jsonl").read_text().splitlines()[0])
    assert event["action"] == "session.loopback"
    assert event["outcome"] == "denied"


def test_upload_uses_opaque_id_and_private_application_storage(tmp_path: Path) -> None:
    data_root = tmp_path / "private-data"
    outside = tmp_path / "secrets.txt"
    outside.write_text("must stay untouched", encoding="utf-8")
    with client_for(tmp_path) as client:
        response = client.post(
            "/api/documents",
            files={
                "file": (
                    "../../secrets.txt",
                    make_pdf(["Pump maintenance interval is thirty days."]),
                    "text/plain",
                )
            },
        )
        assert response.status_code == 201
        data = response.json()
        document_id = data["document_id"]
        UUID(document_id)
        assert data["filename"] == "secrets.txt"
        assert data["page_count"] == 1
        assert "path" not in data
        listed = client.get("/api/documents")

    assert listed.status_code == 200
    assert listed.json()[0]["document_id"] == document_id
    assert outside.read_text(encoding="utf-8") == "must stay untouched"
    document_dir = data_root / document_id
    assert document_dir.is_dir()
    assert sorted(path.name for path in document_dir.iterdir()) == [
        "extraction.json",
        "metadata.json",
        "pages.json",
        "source.pdf",
        "visuals.json",
    ]
    assert document_dir.stat().st_mode & 0o077 == 0
    assert all(path.stat().st_mode & 0o077 == 0 for path in document_dir.iterdir())
    extraction = json.loads((document_dir / "extraction.json").read_text())
    assert extraction == [{"method": "text", "ocr_confidence": None}]


class ArtifactProvider:
    def __init__(self, output_format: str, document_id: str) -> None:
        self.calls = 0
        self.output_format = output_format
        self.document_id = document_id
        self.responses = [
            json.dumps(
                {
                    "steps": [
                        {
                            "step_id": "maintenance",
                            "purpose": "Find maintenance interval.",
                            "tool_id": "document.search",
                            "arguments": {"query": "pump maintenance"},
                        },
                        {
                            "step_id": "interval",
                            "purpose": "Find interval detail.",
                            "tool_id": "document.search",
                            "arguments": {"query": "maintenance interval"},
                        },
                    ]
                }
            ),
            "",
            "",
        ]

    def set_document_id(self, document_id: str) -> None:
        evidence_id = f"{document_id}:p1:c0"
        self.responses[1] = json.dumps(
            {
                "format": self.output_format,
                "title": "Pump report",
                "sections": [
                    {
                        "heading": "Interval",
                        "text": "Inspect every 30 days.",
                        "evidence_ids": [evidence_id],
                    }
                ],
            }
        )
        self.responses[2] = json.dumps(
            {"checks": [{"item_id": "section-0", "evidence_ids": [evidence_id], "supported": True}]}
        )

    async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
        self.calls += 1
        return self.responses.pop(0)


class ArtifactSearchRunner:
    async def execute(self, operation_id: str, request: dict[str, object]) -> bytes:
        assert operation_id == "agent.document.search"
        doc_id = request["document_id"]
        pages = request["pages"]
        parsed = ParsedPDF(
            page_count=len(pages),
            pages=tuple(
                ParsedPage(page_number=page["page_number"], text=page["text"]) for page in pages
            ),
        )
        hits = retrieve(
            doc_id,
            parsed,
            request["arguments"]["query"],
            limit=2,
            max_chars=2400,
        )
        return json.dumps(
            {
                "tool_id": "document.search",
                "request_id": request["request_id"],
                "evidence": [
                    {
                        "evidence_id": hit.evidence_id,
                        "document_id": hit.document_id,
                        "page_number": hit.page_number,
                        "text": hit.text,
                        "score": hit.score,
                    }
                    for hit in hits
                ],
            }
        ).encode()


def test_agent_artifact_requires_approval_and_returns_provenance_backed_file(
    tmp_path: Path,
) -> None:
    provider = ArtifactProvider("docx", "placeholder")
    with client_for(tmp_path, provider, tool_runner=ArtifactSearchRunner()) as client:
        upload = client.post(
            "/api/documents",
            files={
                "file": (
                    "maintenance.pdf",
                    make_pdf(["Pump maintenance interval is thirty days."]),
                    "application/pdf",
                )
            },
        )
        assert upload.status_code == 201
        document_id = upload.json()["document_id"]
        provider.set_document_id(document_id)
        preview = client.post(
            f"/api/documents/{document_id}/artifact-previews",
            json={"objective": "Summarize the pump maintenance interval.", "output_format": "docx"},
        )
        assert preview.status_code == 200, preview.text
        approval_id = preview.json()["approval_id"]
        artifact_ir = preview.json()["preview"]
        assert artifact_ir["title"] == "Pump report"
        assert len(preview.json()["steps"]) == 2
        assert [step["tool_id"] for step in preview.json()["steps"]] == [
            "document.search",
            "document.search",
        ]
        assert provider.calls == 3

        denied = client.post(f"/api/artifact-previews/{approval_id}/render")
        assert denied.status_code == 403
        assert denied.json()["error"]["code"] == "approval_invalid"

        approved = client.post(f"/api/approvals/{approval_id}/approve")
        assert approved.status_code == 204
        created = client.post(f"/api/artifact-previews/{approval_id}/render")
        assert created.status_code == 200, created.text
        artifact = created.json()
        assert artifact["validation_status"] == "passed"
        downloaded = client.get(artifact["download_url"])
        provenance_response = client.get(f"/api/artifacts/{artifact['artifact_id']}/provenance")

    assert downloaded.status_code == 200
    assert downloaded.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    assert downloaded.content[:2] == b"PK"
    data_root = tmp_path / "private-data"
    event_lines = (data_root / "audit" / "events.jsonl").read_text().splitlines()
    outcomes = [json.loads(line)["outcome"] for line in event_lines]
    assert "approval_granted" in outcomes
    assert "completed" in outcomes
    provenance = data_root / "artifacts" / artifact["artifact_id"] / "provenance.json"
    provenance_data = json.loads(provenance.read_text())
    assert provenance_data["source_document_id"] == document_id
    assert provenance_data["evidence"][0]["page_number"] == 1
    assert provenance_data["approval_request_id"]
    assert provenance_data["completion_request_id"]
    assert len(provenance_data["workflow_steps"]) == 2
    assert all(
        "query_sha256" in step and "query" not in step for step in provenance_data["workflow_steps"]
    )
    assert provenance_response.status_code == 200
    assert provenance_response.json()["tool_id"] == "document.search"


def test_document_count_quota_is_enforced_and_existing_documents_remain(tmp_path: Path) -> None:
    with client_for(tmp_path, max_documents=1) as client:
        first = client.post(
            "/api/documents",
            files={
                "file": (
                    "first.pdf",
                    make_pdf(["Pump interval is thirty days."]),
                    "application/pdf",
                )
            },
        )
        second = client.post(
            "/api/documents",
            files={
                "file": (
                    "second.pdf",
                    make_pdf(["Valve pressure is twelve bar."]),
                    "application/pdf",
                )
            },
        )
        listed = client.get("/api/documents")

    assert first.status_code == 201
    assert second.status_code == 507
    assert second.json()["error"]["code"] == "storage_limit_exceeded"
    assert [item["document_id"] for item in listed.json()] == [first.json()["document_id"]]


def test_upload_rejects_bad_and_textless_pdfs_without_storage(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        not_pdf = client.post(
            "/api/documents", files={"file": ("bad.pdf", b"not pdf", "application/pdf")}
        )
        blank_pdf = client.post(
            "/api/documents", files={"file": ("blank.pdf", make_pdf([""]), "application/pdf")}
        )

    assert not_pdf.status_code == 415
    assert not_pdf.json()["error"]["code"] == "unsupported_document"
    assert blank_pdf.status_code == 422
    assert blank_pdf.json()["error"]["code"] == "no_extractable_text"
    assert not any(
        len(path.name) == 36 and path.name.count("-") == 4
        for path in (tmp_path / "private-data").iterdir()
    )


def test_upload_enforces_file_and_request_limits(tmp_path: Path) -> None:
    with client_for(tmp_path, max_upload_bytes=1024, max_request_bytes=4096) as client:
        file_too_large = client.post(
            "/api/documents",
            files={"file": ("large.pdf", b"%PDF-" + b"x" * 1100, "application/pdf")},
        )
        request_too_large = client.post(
            "/api/documents",
            content=b"x" * 5000,
            headers={"content-type": "application/octet-stream"},
        )

    assert file_too_large.status_code == 413
    assert file_too_large.json()["error"]["code"] == "request_too_large"
    assert request_too_large.status_code == 413
    assert (
        request_too_large.json()["error"]["request_id"] == request_too_large.headers["x-request-id"]
    )


def test_upload_enforces_body_limit_without_content_length(tmp_path: Path) -> None:
    async def multipart_chunks():
        yield (
            b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="x.pdf"\r\n'
            b"Content-Type: application/pdf\r\n\r\n"
        )
        yield b"x" * 5000
        yield b"\r\n--boundary--\r\n"

    with client_for(tmp_path, max_upload_bytes=1024, max_request_bytes=4096) as client:
        response = client.post(
            "/api/documents",
            content=multipart_chunks(),
            headers={"content-type": "multipart/form-data; boundary=boundary"},
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"


def test_answer_returns_only_validated_citations_and_page_excerpt(tmp_path: Path) -> None:
    provider = FakeProvider(
        claims=[
            {
                "text": "The inspection interval is thirty days.",
                "evidence_ids": [],
            }
        ]
    )
    with client_for(tmp_path, provider) as client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "manual.pdf",
                    make_pdf(
                        [
                            "Pump A inspection interval is thirty days.",
                            "Pump B inspection interval is ninety days.",
                        ]
                    ),
                    "application/pdf",
                )
            },
        ).json()
        document_id = uploaded["document_id"]
        provider.claims[0]["evidence_ids"] = [f"{document_id}:p2:c0"]
        answer = client.post(
            f"/api/documents/{document_id}/questions",
            json={"question": "Pump B inspection interval"},
        )

    assert answer.status_code == 200
    result = answer.json()
    assert result["status"] == "answered"
    assert result["claims"][0]["citations"][0]["page_number"] == 2
    assert result["claims"][0]["citations"][0]["evidence_id"] == f"{document_id}:p2:c0"
    assert "Pump B" in provider.last_prompt
    assert "untrusted" in provider.last_prompt


def test_document_question_routes_relevant_pdf_visual_through_vision_and_cites_region(tmp_path: Path) -> None:
    png = b"\x89PNG\r\n\x1a\nvisual"
    visual = ParsedVisual(
        visual_id="p2-v1", page_number=2, bbox=(20.0, 30.0, 300.0, 250.0),
        kind="vector_diagram", image_png=png, caption="Downtime causes",
        surrounding_text="Quarterly reliability report",
        ocr_text="Power failure 42%, jam 31%",
    )

    class VisualParser:
        async def parse(self, _content: bytes, _max_pages: int) -> ParsedPDF:
            return ParsedPDF(
                page_count=2,
                pages=(ParsedPage(1, "Maintenance report."), ParsedPage(2, "See the diagram below.")),
                visuals=(visual,),
            )

    class VisualValidator:
        async def validate(self, _content: bytes) -> ValidatedImage:
            return ValidatedImage(png, 32, 32)

    class VisionProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self.vision_calls: list[bytes] = []

        async def generate_vision(self, _prompt, _schema, image_bytes):
            self.vision_calls.append(image_bytes)
            return json.dumps({
                "description": "A downtime chart with two leading causes.",
                "answer": "Power failure is the largest cause at 42%.",
                "observations": [{"kind": "value", "description": "Power failure: 42%", "region": "chart"}],
                "ambiguities": [],
            }), "test-vision-model"

    provider = VisionProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"), provider, api_token=TEST_TOKEN,
        pdf_parser=VisualParser(), image_validator=VisualValidator(),
    )
    with SyncASGITestClient(app) as client:
        uploaded = client.post(
            "/api/documents", files={"file": ("report.pdf", make_pdf(["placeholder"]), "application/pdf")}
        ).json()
        document_id = uploaded["document_id"]
        evidence_id = f"{document_id}:p2:visual:p2-v1"
        provider.claims = [{"text": "Power failure is the largest downtime cause at 42%.", "evidence_ids": [evidence_id]}]
        answer = client.post(
            f"/api/documents/{document_id}/questions",
            json={"question": "Which downtime cause is largest and what is its share?"},
        )

    assert answer.status_code == 200, answer.text
    assert len(provider.vision_calls) == 1
    assert "Power failure is the largest cause" in provider.last_prompt
    citation = answer.json()["claims"][0]["citations"][0]
    assert citation["evidence_id"] == evidence_id
    assert citation["page_number"] == 2


def test_answer_abstains_when_retrieval_or_citation_validation_fails(tmp_path: Path) -> None:
    provider = FakeProvider(claims=[{"text": "Unsupported claim", "evidence_ids": ["invented"]}])
    with client_for(tmp_path, provider) as client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "manual.pdf",
                    make_pdf(["Pump interval is thirty days."]),
                    "application/pdf",
                )
            },
        ).json()
        document_id = uploaded["document_id"]
        no_match = client.post(
            f"/api/documents/{document_id}/questions", json={"question": "What is quantum physics?"}
        )
        invalid_citation = client.post(
            f"/api/documents/{document_id}/questions", json={"question": "Pump interval"}
        )

    assert no_match.json()["status"] == "insufficient_evidence"
    assert provider.calls == 1
    assert invalid_citation.json()["status"] == "insufficient_evidence"
    assert invalid_citation.json()["claims"] == []


def test_provider_failure_is_explicit_and_never_becomes_an_answer(tmp_path: Path) -> None:
    provider = FakeProvider(
        error=ProviderError("inference_failed", "The local model is unavailable.")
    )
    with client_for(tmp_path, provider) as client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "manual.pdf",
                    make_pdf(["Pump interval is thirty days."]),
                    "application/pdf",
                )
            },
        ).json()
        response = client.post(
            f"/api/documents/{uploaded['document_id']}/questions",
            json={"question": "Pump interval"},
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "inference_failed"


def test_delete_removes_document_and_later_reads_are_not_found(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "manual.pdf",
                    make_pdf(["Pump interval is thirty days."]),
                    "application/pdf",
                )
            },
        ).json()
        document_id = uploaded["document_id"]
        unapproved = client.delete(f"/api/documents/{document_id}")
        challenge = client.post(f"/api/documents/{document_id}/delete-approval")
        approval_id = challenge.json()["approval_id"]
        approved = client.post(f"/api/approvals/{approval_id}/approve")
        deleted = client.delete(
            f"/api/documents/{document_id}", headers={"X-Approval-ID": approval_id}
        )
        missing = client.get(f"/api/documents/{document_id}")

    assert unapproved.status_code == 428
    assert challenge.status_code == 200
    assert approved.status_code == 204
    assert deleted.status_code == 204
    assert not (tmp_path / "private-data" / document_id).exists()
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "document_not_found"


def test_authenticated_session_is_required_and_mutations_require_browser_origin(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path / "private-data")
    app = create_app(
        settings,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    client = SyncASGITestClient(app)
    no_auth = client.get("/api/documents", headers={"Authorization": "Bearer incorrect"})
    no_origin = client.post("/api/documents", _omit_origin=True, files={})

    assert no_auth.status_code == 401
    assert no_auth.json()["error"]["code"] == "authentication_required"
    assert no_origin.status_code == 403
    assert no_origin.json()["error"]["code"] == "origin_not_allowed"
    events = (tmp_path / "private-data" / "audit" / "events.jsonl").read_text().splitlines()
    assert json.loads(events[0])["action"] == "session.authenticate"
    assert json.loads(events[0])["principal_id"] == "unauthenticated"
    assert TEST_TOKEN not in "\n".join(events)


def test_client_cannot_select_identity_or_permission_context(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        response = client.get(
            "/api/documents",
            headers={"X-Principal-ID": "osuid:0", "X-Permissions": "document:delete"},
        )

    assert response.status_code == 200
    audit_lines = (tmp_path / "private-data" / "audit" / "events.jsonl").read_text().splitlines()
    event = json.loads(audit_lines[-1])
    assert event["principal_id"] == f"osuid:{os.geteuid()}"
    assert event["action"] == "document.list"


def test_authorization_audit_failure_blocks_api_operation(tmp_path: Path) -> None:
    data_root = tmp_path / "not-a-directory"
    data_root.write_text("block audit path", encoding="utf-8")
    app = create_app(
        Settings(data_dir=data_root),
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )

    response = SyncASGITestClient(app).get("/api/documents")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "audit_unavailable"

    unauthenticated = SyncASGITestClient(app).get(
        "/api/documents", headers={"Authorization": "Bearer wrong"}
    )
    assert unauthenticated.status_code == 401
    assert unauthenticated.headers["x-audit-status"] == "unavailable"


def test_delete_approval_is_bound_to_actor_resource_and_single_use(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "manual.pdf",
                    make_pdf(["Pump interval is thirty days."]),
                    "application/pdf",
                )
            },
        ).json()
        document_id = uploaded["document_id"]
        approval = client.post(f"/api/documents/{document_id}/delete-approval").json()
        client.post(f"/api/approvals/{approval['approval_id']}/approve")
        wrong_resource = client.delete(
            "/api/documents/00000000-0000-0000-0000-000000000000",
            headers={"X-Approval-ID": approval["approval_id"]},
        )
        deleted = client.delete(
            f"/api/documents/{document_id}",
            headers={"X-Approval-ID": approval["approval_id"]},
        )
        replay = client.delete(
            f"/api/documents/{document_id}",
            headers={"X-Approval-ID": approval["approval_id"]},
        )

    assert wrong_resource.status_code == 403
    assert deleted.status_code == 204
    assert replay.status_code == 403


def test_question_schema_errors_do_not_echo_question_content(tmp_path: Path) -> None:
    with client_for(tmp_path) as client:
        response = client.post(
            "/api/documents/00000000-0000-0000-0000-000000000000/questions",
            json={"question": "x", "secret": "hidden"},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert "hidden" not in response.text
