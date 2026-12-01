from __future__ import annotations

import json

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from core.control_plane.identity import LocalPrincipal, LocalSessionIdentity
from core.document_ai.image_validation import ValidatedImage
from tests.helpers import TEST_TOKEN, InProcessPDFParser, SyncASGITestClient, make_pdf


class WorkflowImageValidator:
    async def validate(self, content: bytes) -> ValidatedImage:
        assert content == b"image-input"
        return ValidatedImage(b"normalized-image", 320, 240)


class WorkflowProvider:
    def __init__(self, *, invalid_reasoning_source: bool = False) -> None:
        self.invalid_reasoning_source = invalid_reasoning_source
        self.calls: list[str] = []

    async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
        self.calls.append("document")
        evidence = json.loads(prompt.split("UNTRUSTED EVIDENCE JSON:\n", 1)[1])
        return json.dumps(
            {
                "claims": [
                    {
                        "text": "Inspect the pump monthly.",
                        "evidence_ids": [evidence[0]["evidence_id"]],
                    }
                ]
            }
        )

    async def generate_vision(self, prompt, response_schema, image_bytes):
        self.calls.append("vision")
        return json.dumps(
            {
                "description": "A pressure gauge is visible.",
                "answer": "The gauge is in the marked range.",
                "observations": [],
                "ambiguities": [],
            }
        ), "qwen3-vl:2b-instruct-q4_K_M"

    async def generate_reasoning(self, prompt, response_schema):
        self.calls.append("reasoning")
        context = json.loads(prompt.split("UNTRUSTED WORKFLOW INPUT JSON:\n", 1)[1])
        refs = (
            ["sha256:" + "f" * 64]
            if self.invalid_reasoning_source
            else [
                context["document_claims"][0]["sources"][0]["evidence_id"],
                context["visual_result"]["source_ref"],
            ]
        )
        return json.dumps(
            {
                "summary": "The source supports a monthly inspection.",
                "findings": [
                    {"text": "Schedule the monthly pump inspection.", "source_refs": refs}
                ],
                "recommendation": "Use a monthly checklist.",
                "uncertainties": [],
            }
        ), "qwen2.5:3b"

    async def generate_coding(self, prompt, response_schema):
        self.calls.append("coding")
        return json.dumps(
            {
                "content": "print('monthly pump inspection')\n",
                "explanation": "Prints the inspection reminder.",
            }
        ), "qwen2.5-coder:7b"


def _upload_document(client: SyncASGITestClient) -> str:
    response = client.post(
        "/api/documents",
        files={
            "file": (
                "inspection.pdf",
                make_pdf(["The pump requires inspection every thirty days."]),
                "application/pdf",
            )
        },
    )
    assert response.status_code == 201
    return response.json()["document_id"]


def _workflow(client: SyncASGITestClient, document_id: str):
    return client.post(
        "/api/workflows/industrial",
        data={
            "document_id": document_id,
            "document_question": "How often should the pump be inspected?",
            "vision_task_kind": "chart_interpretation",
            "vision_question": "What condition is visible?",
            "coding_goal": "Print an inspection reminder.",
        },
        files={"image": ("gauge.png", b"image-input", "image/png")},
    )


def test_industrial_workflow_composes_four_stages_and_keeps_execution_separate(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path / "private")
    provider = WorkflowProvider()
    app = create_app(
        settings,
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
        image_validator=WorkflowImageValidator(),
    )
    with SyncASGITestClient(app) as client:
        document_id = _upload_document(client)
        response = _workflow(client, document_id)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [stage["stage"] for stage in body["stages"]] == [
        "document",
        "vision",
        "reasoning",
        "coding",
    ]
    assert body["coding_result"]["generated_code"].startswith("print(")
    assert [stage["status"] for stage in body["execution_trace"]] == [
        "completed",
        "completed",
        "completed",
        "completed",
    ]
    # This injected test provider does not expose router instrumentation; no model use is invented.
    assert body["inference_trace"] == []
    assert all(not stage["model_trace"] for stage in body["execution_trace"])
    assert provider.calls == ["document", "vision", "reasoning", "coding"]
    audit = (settings.data_dir / "audit" / "events.jsonl").read_text()
    assert '"action":"workflow.industrial"' in audit
    assert '"action":"reasoning.synthesize"' in audit


def test_industrial_workflow_denial_stops_before_inference(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path / "private")
    identity = LocalSessionIdentity(tmp_path / "token", api_token=TEST_TOKEN)
    identity.principal = LocalPrincipal(
        principal_id="restricted", permissions=frozenset({"document:ingest"})
    )
    provider = WorkflowProvider()
    app = create_app(
        settings,
        provider,
        identity=identity,
        pdf_parser=InProcessPDFParser(),
        image_validator=WorkflowImageValidator(),
    )
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/workflows/industrial",
            data={
                "document_id": "00000000-0000-0000-0000-000000000001",
                "document_question": "How often?",
                "coding_goal": "Create a reminder.",
            },
            files={"image": ("gauge.png", b"image-input", "image/png")},
        )
    assert response.status_code == 403
    assert [
        stage["status"] for stage in response.json()["error"]["execution_trace"]
    ] == ["skipped", "skipped", "skipped", "skipped"]
    assert provider.calls == []
    audit = (settings.data_dir / "audit" / "events.jsonl").read_text()
    assert '"action":"workflow.industrial"' in audit and '"outcome":"denied"' in audit


def test_industrial_workflow_rejects_reasoning_with_unknown_provenance(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path / "private")
    provider = WorkflowProvider(invalid_reasoning_source=True)
    app = create_app(
        settings,
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
        image_validator=WorkflowImageValidator(),
    )
    with SyncASGITestClient(app) as client:
        document_id = _upload_document(client)
        response = _workflow(client, document_id)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "reasoning_output_invalid"
    assert provider.calls == ["document", "vision", "reasoning"]
    audit = (settings.data_dir / "audit" / "events.jsonl").read_text()
    assert '"reason_code":"reasoning_output_invalid"' in audit


def test_insufficient_document_evidence_stops_dependent_stages(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path / "private")
    provider = WorkflowProvider()
    app = create_app(
        settings,
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
        image_validator=WorkflowImageValidator(),
    )
    with SyncASGITestClient(app) as client:
        document_id = _upload_document(client)
        response = client.post(
            "/api/workflows/industrial",
            data={
                "document_id": document_id,
                "document_question": "What is the orbital launch procedure?",
                "coding_goal": "Create a reminder.",
            },
            files={"image": ("gauge.png", b"image-input", "image/png")},
        )
    assert response.status_code == 422
    execution_trace = response.json()["error"]["execution_trace"]
    assert [stage["status"] for stage in execution_trace] == [
        "failed",
        "skipped",
        "skipped",
        "skipped",
    ]
    assert all(
        not event["used_for_inference"]
        for event in response.json()["error"]["inference_trace"]
    )
    assert provider.calls == []
