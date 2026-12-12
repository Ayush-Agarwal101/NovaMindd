from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import (
    _canonicalize_workflow_sources,
    _compact_document_vision_handoff,
    _workflow_coding_failure_code,
    _workflow_stage_failure_message,
    create_app,
)
from apps.api.sovereign_api.schemas import CodingTaskResponse
from core.agents.unified_workflow import (
    PlannerOutputMalformed,
    PlanValidationFailure,
    UnifiedPlan,
    build_workflow_template,
    parse_planner_output,
    planner_correction_prompt,
    planner_prompt,
    planner_response_schema,
    validate_plan_inputs,
    validate_stage_ids,
)
from core.control_plane.identity import LocalPrincipal, LocalSessionIdentity
from core.control_plane.platform_settings import PlatformSettings
from core.inference import routing
from core.inference.provider import ProviderError
from core.inference.routing import VISION_MODEL_ID, ModelRouter, TaskCategory
from tests.helpers import TEST_TOKEN, InProcessPDFParser, SyncASGITestClient, make_pdf

_ALLOWED_STAGE_IDS = [f"stage-{index}" for index in range(1, 9)]
_STAGE_ID_ALIASES = {
    "first": "stage-1",
    "later": "stage-2",
    "execute": "stage-1",
    "read": "stage-1",
    "read_report": "stage-1",
    "user_task": "stage-1",
    "visual": "stage-1",
    "think": "stage-1",
    "same": "stage-1",
    "summarize": "stage-2",
    "analyze": "stage-2",
    "analyze_results": "stage-2",
    "code": "stage-3",
    "chart": "stage-3",
}


def _stage(stage_id: str, pipeline: str, **extra: object) -> dict[str, object]:
    supplied_stage_id = _STAGE_ID_ALIASES.get(stage_id, stage_id)
    dependencies = extra.get("depends_on", [])
    if isinstance(dependencies, list):
        extra["depends_on"] = [
            _STAGE_ID_ALIASES.get(value, value) if isinstance(value, str) else value
            for value in dependencies
        ]
    return {
        "stage_id": supplied_stage_id,
        "pipeline": pipeline,
        "instruction": f"Perform {pipeline} work",
        "depends_on": [],
        "document_ids": [],
        "image_ids": [],
        **extra,
    }


@pytest.mark.parametrize(
    "pipelines",
    [
        ["document"],
        ["vision"],
        ["reasoning"],
        ["coding"],
        ["document", "reasoning"],
        ["vision", "reasoning", "coding"],
    ],
)
def test_plans_allow_task_specific_pipeline_combinations(pipelines: list[str]) -> None:
    plan = UnifiedPlan(
        summary="Task specific plan",
        stages=[
            _stage(f"stage-{index + 1}", pipeline)
            for index, pipeline in enumerate(pipelines)
        ],
    )
    assert [stage.pipeline for stage in plan.stages] == pipelines


def test_plan_rejects_forward_dependency_and_unapproved_pipeline() -> None:
    with pytest.raises(ValidationError):
        UnifiedPlan(
            summary="Invalid dependency",
            stages=[
                _stage("first", "reasoning", depends_on=["later"]),
                _stage("later", "coding"),
            ],
        )
    invalid = _stage("execute", "coding")
    invalid["pipeline"] = "execute"
    with pytest.raises(ValidationError):
        UnifiedPlan(summary="No execution operation", stages=[invalid])


def test_plan_attachment_references_are_bound_to_user_inputs() -> None:
    from uuid import uuid4

    document_id = uuid4()
    plan = UnifiedPlan(
        summary="Read the attachment",
        stages=[_stage("read", "document", document_ids=[str(document_id)])],
    )
    validate_plan_inputs(plan, {document_id}, set())
    with pytest.raises(ValueError, match="attachment_reference_not_submitted"):
        validate_plan_inputs(plan, set(), set())
    vision_plan = UnifiedPlan(
        summary="Inspect the image",
        stages=[_stage("visual", "vision", image_ids=["image-0"])],
    )
    validate_plan_inputs(vision_plan, set(), {"image-0"})
    with pytest.raises(ValueError, match="attachment_reference_not_submitted"):
        validate_plan_inputs(vision_plan, set(), set())


def test_attachment_ids_must_be_placed_on_the_matching_producer_pipeline() -> None:
    from uuid import UUID

    document_id = UUID("12345678-1234-5678-1234-567812345678")
    invalid = UnifiedPlan(
        summary="Analyze the document",
        stages=[
            _stage("read", "document", document_ids=[str(document_id)]),
            _stage(
                "analyze",
                "reasoning",
                depends_on=["read"],
                document_ids=[str(document_id)],
            ),
        ],
    )
    with pytest.raises(PlanValidationFailure) as caught:
        validate_plan_inputs(invalid, {document_id}, set())
    assert caught.value.safe_diagnostics() == {
        "category": "raw_attachment_not_allowed_for_pipeline",
        "stage_index": 1,
        "field": "document_ids",
        "expected_reference_type": "dependency_stage_output",
    }


def test_stage_ids_must_be_selected_from_the_supplied_set() -> None:
    plan = UnifiedPlan(summary="Plan", stages=[_stage("invented-stage", "reasoning")])
    with pytest.raises(PlanValidationFailure) as caught:
        validate_stage_ids(plan, set(_ALLOWED_STAGE_IDS))
    assert caught.value.safe_diagnostics() == {
        "category": "stage_id_not_provided",
        "stage_index": 0,
        "field": "stage_id",
        "expected_reference_type": "provided_stage_id",
    }


def test_llm_plan_selection_examples_cover_analysis_code_and_vision() -> None:
    document_id = "12345678-1234-5678-1234-567812345678"
    ordinary_analysis = UnifiedPlan(
        summary="Analyze the report",
        stages=[
            _stage("read", "document", document_ids=[document_id]),
            _stage("analyze", "reasoning", depends_on=["read"]),
        ],
    )
    explicit_code = UnifiedPlan(
        summary="Analyze the report and generate a visualization",
        stages=[
            _stage("read", "document", document_ids=[document_id]),
            _stage("analyze", "reasoning", depends_on=["read"]),
            _stage("chart", "coding", depends_on=["analyze"]),
        ],
    )
    visual_interpretation = UnifiedPlan(
        summary="Interpret the supplied chart",
        stages=[
            _stage("visual", "vision", image_ids=["image-0"]),
            _stage("analyze", "reasoning", depends_on=["visual"]),
        ],
    )
    assert [stage.pipeline for stage in ordinary_analysis.stages] == ["document", "reasoning"]
    assert ordinary_analysis.stages[0].depends_on == []
    assert ordinary_analysis.stages[1].depends_on == ["stage-1"]
    assert [stage.pipeline for stage in explicit_code.stages] == [
        "document",
        "reasoning",
        "coding",
    ]
    assert [stage.depends_on for stage in explicit_code.stages] == [
        [],
        ["stage-1"],
        ["stage-2"],
    ]
    assert [stage.pipeline for stage in visual_interpretation.stages] == [
        "vision",
        "reasoning",
    ]
    validate_plan_inputs(visual_interpretation, set(), {"image-0"})
    validate_stage_ids(visual_interpretation, set(_ALLOWED_STAGE_IDS))


@pytest.mark.parametrize(
    ("documents", "images", "task", "pipelines", "dependencies"),
    [
        (
            ["doc"],
            [],
            "Summarize the PDF and extract key findings.",
            ["document", "reasoning"],
            [[], ["stage-1"]],
        ),
        (
            ["doc"],
            [],
            "Analyze the PDF and generate a Python visualization script.",
            ["document", "reasoning", "coding"],
            [[], ["stage-1"], ["stage-1", "stage-2"]],
        ),
        (
            [],
            ["image-0"],
            "Interpret this chart and explain its trend.",
            ["vision", "reasoning"],
            [[], ["stage-1"]],
        ),
        (
            ["doc"],
            ["image-0"],
            "Analyze the PDF together with the attached chart.",
            ["document", "vision", "reasoning"],
            [[], ["stage-1"], ["stage-1", "stage-2"]],
        ),
    ],
)
def test_backend_workflow_templates_place_attachments_and_dependencies(
    documents, images, task, pipelines, dependencies
) -> None:
    from uuid import UUID

    document_ids = [UUID("12345678-1234-5678-1234-567812345678")] if documents else []
    plan = build_workflow_template(task, document_ids, images)
    assert [stage.pipeline for stage in plan.stages] == pipelines
    assert [stage.depends_on for stage in plan.stages] == dependencies
    assert plan.stages[0].depends_on == []
    assert all(
        all(int(dependency.rsplit("-", 1)[1]) < index + 1 for dependency in stage.depends_on)
        for index, stage in enumerate(plan.stages)
    )
    assert [stage.document_ids for stage in plan.stages] == [
        document_ids if stage.pipeline == "document" else [] for stage in plan.stages
    ]
    assert [stage.image_ids for stage in plan.stages] == [
        images if stage.pipeline == "vision" else [] for stage in plan.stages
    ]


def test_multi_attachment_template_routes_each_kind_only_to_its_producer_stage() -> None:
    from uuid import UUID

    documents = [UUID("12345678-1234-5678-1234-567812345678"), UUID("22345678-1234-5678-1234-567812345678")]
    images = ["image-0", "image-1"]
    plan = build_workflow_template("Compare these source materials", documents, images)
    validate_plan_inputs(plan, set(documents), set(images))
    document_stage = next(stage for stage in plan.stages if stage.pipeline == "document")
    vision_stage = next(stage for stage in plan.stages if stage.pipeline == "vision")
    assert document_stage.document_ids == documents and document_stage.image_ids == []
    assert vision_stage.image_ids == images and vision_stage.document_ids == []
    assert all(not stage.document_ids and not stage.image_ids for stage in plan.stages if stage.pipeline in {"reasoning", "coding"})


def test_planner_context_supplies_valid_attachment_and_stage_ids() -> None:
    from uuid import UUID

    document_id = UUID("12345678-1234-5678-1234-567812345678")
    context = [
        {
            "reference": str(document_id),
            "kind": "document",
            "filename": "annual-report.pdf",
            "page_count": 4,
        },
        {"reference": "image-0", "kind": "image", "filename": "chart.png"},
    ]
    prompt = planner_prompt(
        "Interpret the image and summarize the report.",
        [document_id],
        ["image-0"],
        allowed_stage_ids=_ALLOWED_STAGE_IDS,
        attachment_context=context,
    )
    assert "You, the local LLM, decide intent" in prompt
    assert "AVAILABLE_STAGE_IDS" in prompt and '"stage-8"' in prompt
    assert '"kind": "document"' in prompt and "annual-report.pdf" in prompt
    assert '"reference": "image-0"' in prompt
    assert "never invent either" in prompt


def test_planner_response_schema_constrains_ids_to_available_references() -> None:
    from uuid import UUID

    document_id = UUID("12345678-1234-5678-1234-567812345678")
    schema = planner_response_schema([document_id], ["image-0"], _ALLOWED_STAGE_IDS)
    stage_properties = schema["$defs"]["PlannedStage"]["properties"]
    assert stage_properties["stage_id"]["enum"] == _ALLOWED_STAGE_IDS
    assert stage_properties["depends_on"]["items"]["enum"] == _ALLOWED_STAGE_IDS
    assert stage_properties["document_ids"]["items"]["enum"] == [str(document_id)]
    assert stage_properties["image_ids"]["items"]["enum"] == ["image-0"]


def test_planner_diagnostics_identify_attachment_field_without_exposing_reference() -> None:
    from uuid import uuid4

    private_reference = uuid4()
    plan = UnifiedPlan(
        summary="Read the uploaded document",
        stages=[_stage("read", "document", document_ids=[str(private_reference)])],
    )
    with pytest.raises(PlanValidationFailure) as caught:
        validate_plan_inputs(plan, set(), set())
    diagnostics = caught.value.safe_diagnostics()
    assert diagnostics == {
        "category": "attachment_reference_not_submitted",
        "stage_index": 0,
        "field": "document_ids",
        "expected_reference_type": "submitted_document_id",
    }
    correction = planner_correction_prompt(
        "Read the PDF.",
        [],
        [],
        json.dumps(plan.model_dump(mode="json")),
        "plan_validation",
        diagnostics,
        allowed_stage_ids=_ALLOWED_STAGE_IDS,
        attachment_context=[],
    )
    assert '"field": "document_ids"' in correction
    assert str(private_reference) not in json.dumps(diagnostics)


@pytest.mark.parametrize(
    ("stages", "documents", "images"),
    [
        ([_stage("think", "reasoning")], set(), set()),
        (
            [
                _stage("read", "document", document_ids=["12345678-1234-5678-1234-567812345678"]),
                _stage("summarize", "reasoning", depends_on=["read"]),
            ],
            {"12345678-1234-5678-1234-567812345678"},
            set(),
        ),
    ],
)
def test_single_and_multi_stage_plan_validation(stages, documents, images) -> None:
    from uuid import UUID

    plan = parse_planner_output(json.dumps({"summary": "Valid plan", "stages": stages}))
    validate_plan_inputs(plan, {UUID(value) for value in documents}, images)


def test_document_reasoning_coding_plan_uses_only_prior_stage_outputs() -> None:
    from uuid import UUID

    document_id = UUID("12345678-1234-5678-1234-567812345678")
    plan = UnifiedPlan(
        summary="Analyze the report and generate a chart script",
        stages=[
            _stage("read", "document", document_ids=[str(document_id)]),
            _stage("analyze", "reasoning", depends_on=["read"]),
            _stage("chart", "coding", depends_on=["analyze"]),
        ],
    )
    validate_plan_inputs(plan, {document_id}, set())
    validate_stage_ids(plan, set(_ALLOWED_STAGE_IDS))
    assert [stage.pipeline for stage in plan.stages] == ["document", "reasoning", "coding"]


def test_document_reasoning_plan_satisfies_ordinary_financial_analysis() -> None:
    from uuid import UUID

    document_id = UUID("12345678-1234-5678-1234-567812345678")
    plan = UnifiedPlan(
        summary="Summarize financial performance and limitations",
        stages=[
            _stage("read_report", "document", document_ids=[str(document_id)]),
            _stage("analyze_results", "reasoning", depends_on=["read_report"]),
        ],
    )
    validate_plan_inputs(plan, {document_id}, set())
    validate_stage_ids(plan, set(_ALLOWED_STAGE_IDS))
    assert [stage.pipeline for stage in plan.stages] == ["document", "reasoning"]


@pytest.mark.parametrize(
    ("category", "field", "expected_correction"),
    [
        (
            "dependency_not_prior_stage",
            "depends_on",
            "Reorder stages so each dependency names an exact stage_id",
        ),
        (
            "first_stage_dependencies_not_empty",
            "depends_on",
            "The first stage must have depends_on: []",
        ),
        (
            "dependency_cycle",
            "depends_on",
            "Break the dependency cycle",
        ),
        (
            "raw_attachment_not_allowed_for_pipeline",
            "document_ids",
            "Remove raw document_ids and image_ids from Reasoning/Coding",
        ),
    ],
)
def test_correction_prompt_explains_specific_stage_wiring_failure(
    category, field, expected_correction
) -> None:
    diagnostics = {
        "category": category,
        "stage_index": 1,
        "field": field,
        "expected_reference_type": "prior_stage_id"
        if category == "dependency_not_prior_stage"
        else "dependency_stage_output",
    }
    prompt = planner_correction_prompt(
        "Analyze the attached report.",
        [],
        [],
        "{}",
        "plan_validation",
        diagnostics,
        allowed_stage_ids=_ALLOWED_STAGE_IDS,
        attachment_context=[],
    )
    assert "zero-based stage index 1" in prompt
    assert expected_correction in prompt


class PlannerProvider:
    def __init__(self, *, fail_reasoning: bool = False) -> None:
        self.reasoning_calls = 0
        self.coding_calls = 0
        self.fail_reasoning = fail_reasoning

    async def generate_reasoning(self, prompt, response_schema):
        self.reasoning_calls += 1
        if self.reasoning_calls == 1:
            stages = (
                [
                    _stage("think", "reasoning"),
                    _stage("code", "coding", depends_on=["think"]),
                ]
                if self.fail_reasoning
                else [_stage("code", "coding")]
            )
            return json.dumps(
                {"summary": "Plan the requested task", "stages": stages}
            ), "qwen2.5:3b"
        if self.fail_reasoning:
            raise ProviderError("model_unavailable", "Local model unavailable.")
        return json.dumps(
            {"result": "Reviewed the requested task.", "source_refs": []}
        ), "qwen2.5:3b"

    async def generate_coding(self, prompt, response_schema):
        self.coding_calls += 1
        return json.dumps(
            {"content": "print('ready')\n", "explanation": "Prints ready."}
        ), "qwen2.5-coder:7b"


def test_standalone_reasoning_accepts_natural_language_without_sources(tmp_path) -> None:
    class StandaloneReasoner:
        async def generate_reasoning(self, prompt, response_schema):
            assert '"allowed_sources":[]' in prompt
            return json.dumps({"result": "A concise standalone explanation.", "source_refs": []}), "qwen2.5:3b"

    app = create_app(Settings(data_dir=tmp_path / "private"), StandaloneReasoner(), api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        proposed = client.post(
            "/api/workflows/plan",
            data={"task": "Explain why bounded execution is useful.", "document_ids": "[]"},
        )
        plan = proposed.json()
        assert [stage["pipeline"] for stage in plan["plan"]["stages"]] == ["reasoning"]
        client.post(f"/api/approvals/{plan['approval_id']}/approve")
        result = client.post(f"/api/workflows/{plan['plan_id']}/execute")
    assert result.status_code == 200, result.text
    assert result.json()["final_result"]["result"] == "A concise standalone explanation."
    assert result.json()["final_result"]["citations"] == []


def test_explicit_plan_approval_precedes_execution_and_coding_is_generation_only(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path / "private")
    provider = PlannerProvider()
    identity = LocalSessionIdentity(tmp_path / "token", api_token=TEST_TOKEN)
    app = create_app(settings, provider, identity=identity)
    with SyncASGITestClient(app) as client:
        proposed = client.post(
            "/api/workflows/plan",
            data={"task": "Generate a short Python greeting.", "document_ids": "[]"},
        )
        assert proposed.status_code == 200, proposed.text
        plan = proposed.json()
        assert [stage["pipeline"] for stage in plan["plan"]["stages"]] == ["coding"]
        denied = client.post(f"/api/workflows/{plan['plan_id']}/execute")
        assert denied.status_code == 403
        approved = client.post(f"/api/approvals/{plan['approval_id']}/approve")
        assert approved.status_code == 204
        executed = client.post(f"/api/workflows/{plan['plan_id']}/execute")
        restored = client.get(f"/api/workflows/{plan['plan_id']}")
        duplicate = client.post(f"/api/workflows/{plan['plan_id']}/execute")
    assert executed.status_code == 200, executed.text
    result = executed.json()
    assert result["status"] == "completed"
    assert result["stages"][0]["output"]["generated_code"] == "print('ready')\n"
    assert restored.status_code == 200
    assert restored.json()["result"] == result
    assert duplicate.status_code == 404
    identity.principal = LocalPrincipal(
        principal_id="different-owner", permissions=frozenset({"workflow:run"})
    )
    with SyncASGITestClient(app) as client:
        foreign_snapshot = client.get(f"/api/workflows/{plan['plan_id']}")
    assert foreign_snapshot.status_code == 404
    assert provider.coding_calls == 1
    assert not any(stage["pipeline"] == "execute" for stage in result["stages"])
    # Fakes do not emit router instrumentation; the trace correctly makes no inference claim.
    assert result["inference_trace"] == []


def test_disconnected_execution_request_keeps_run_available_and_explicit_cancel_works(
    tmp_path,
) -> None:
    class HangingCodingProvider(PlannerProvider):
        def __init__(self) -> None:
            super().__init__()
            self.started = asyncio.Event()

        async def generate_coding(self, prompt, response_schema):
            self.coding_calls += 1
            self.started.set()
            await asyncio.Event().wait()

    async def exercise() -> None:
        provider = HangingCodingProvider()
        app = create_app(Settings(data_dir=tmp_path / "private"), provider, api_token=TEST_TOKEN)
        headers = {
            "Authorization": f"Bearer {TEST_TOKEN}",
            "Origin": "http://127.0.0.1:5173",
        }
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            proposed_response = await client.post(
                "/api/workflows/plan",
                data={"task": "Generate a Python script.", "document_ids": "[]"},
                headers=headers,
            )
            assert proposed_response.status_code == 200
            proposed = proposed_response.json()
            await client.post(f"/api/approvals/{proposed['approval_id']}/approve", headers=headers)
            execution_request = asyncio.create_task(
                client.post(f"/api/workflows/{proposed['plan_id']}/execute", headers=headers)
            )
            await asyncio.wait_for(provider.started.wait(), timeout=1)
            execution_request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await execution_request

            restored = await client.get(f"/api/workflows/{proposed['plan_id']}", headers=headers)
            assert restored.status_code == 200
            assert restored.json()["status"] == "running"
            assert restored.json()["stages"][0]["status"] == "running"
            duplicate = await client.post(
                f"/api/workflows/{proposed['plan_id']}/execute", headers=headers
            )
            assert duplicate.status_code == 404
            cancelled = await client.post(
                f"/api/workflows/{proposed['plan_id']}/cancel", headers=headers
            )
            assert cancelled.status_code == 200
            assert cancelled.json()["status"] == "cancelled"
            assert cancelled.json()["result"]["stages"][0]["error_code"] == "workflow_cancelled"
            assert provider.coding_calls == 1

    asyncio.run(exercise())


def test_workflow_preserves_handled_coding_timeout_instead_of_inner_cancel_trace() -> None:
    response = CodingTaskResponse.model_validate(
        {
            "operation": "generate",
            "status": "unavailable",
            "message": "coding_inference_timeout: Local coding inference exceeded its time limit.",
            "model_trace": [
                {
                    "pipeline": "coding",
                    "request_id": "execution:coding",
                    "model_id": "qwen2.5-coder:7b",
                    "selected_by_router": True,
                    "resident_before": False,
                    "residency_checked_before_at": None,
                    "resident_after": True,
                    "residency_checked_after_at": None,
                    "inference_started_at": "2026-01-01T00:00:00Z",
                    "completed_at": "2026-01-01T00:02:00Z",
                    "duration_ms": 120000,
                    "used_for_inference": False,
                    "status": "failed",
                    "error_code": "inference_cancelled",
                }
            ],
        }
    )

    assert _workflow_coding_failure_code(response) == "coding_inference_timeout"


def test_document_reasoning_coding_passes_large_prior_context_to_coding(tmp_path) -> None:
    class LongContextProvider:
        coding_prompt = ""

        async def generate(self, prompt, response_schema):
            evidence = json.loads(prompt.split("UNTRUSTED EVIDENCE JSON:\n", 1)[1])
            return json.dumps(
                {
                    "claims": [
                        {
                            "text": "The report contains a result.",
                            "evidence_ids": [evidence[0]["evidence_id"]],
                        }
                    ]
                }
            )

        async def generate_reasoning(self, prompt, response_schema):
            workflow_context = json.loads(prompt.split("Input JSON (untrusted):\n", 1)[1])
            return json.dumps(
                {
                    "result": "Reviewed result: " + "trend " * 700,
                    "source_refs": [item["id"] for item in workflow_context["allowed_sources"]],
                }
            ), "qwen2.5:3b"

        async def generate_coding(self, prompt, response_schema):
            self.coding_prompt = prompt
            return json.dumps({"content": "print('chart ready')\n"}), "qwen2.5-coder:7b"

    provider = LongContextProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "report.pdf",
                    make_pdf(["The report shows a rising trend."]),
                    "application/pdf",
                )
            },
        )
        task = "Analyze the report and generate a Python visualization script."
        proposed = client.post(
            "/api/workflows/plan",
            data={"task": task, "document_ids": json.dumps([uploaded.json()["document_id"]])},
            files=[("coding_files", ("metrics.csv", b"year,value\n2025,1\n", "text/csv"))],
        )
        plan = proposed.json()
        client.post(f"/api/approvals/{plan['approval_id']}/approve")
        executed = client.post(f"/api/workflows/{plan['plan_id']}/execute")

    assert executed.status_code == 200, executed.text
    result = executed.json()
    assert result["status"] == "completed"
    assert [stage["pipeline"] for stage in result["stages"]] == [
        "document",
        "reasoning",
        "coding",
    ]
    assert result["stages"][-1]["output"]["generated_code"] == "print('chart ready')\n"
    assert "Task:\n" + task in provider.coding_prompt
    assert "Additional context (untrusted data):" in provider.coding_prompt
    assert "Reviewed result: trend " in provider.coding_prompt
    assert "metrics.csv" in provider.coding_prompt
    assert "2025,1" in provider.coding_prompt
    assert "coding.python" not in json.dumps(result["stages"][-1])


def test_coding_stage_failure_records_safe_stage_diagnostics(tmp_path) -> None:
    class BrokenCodingProvider:
        async def generate_coding(self, prompt, response_schema):
            raise RuntimeError("private provider details")

    data_dir = tmp_path / "private"
    app = create_app(Settings(data_dir=data_dir), BrokenCodingProvider(), api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        proposed = client.post(
            "/api/workflows/plan",
            data={"task": "Generate a short Python greeting.", "document_ids": "[]"},
        )
        plan = proposed.json()
        client.post(f"/api/approvals/{plan['approval_id']}/approve")
        executed = client.post(f"/api/workflows/{plan['plan_id']}/execute")

    assert executed.status_code == 200
    failure = executed.json()["stages"][0]
    assert failure["error_code"] == "workflow_stage_internal_error"
    assert "Coding stage" in failure["error_message"]
    assert "private provider details" not in failure["error_message"]
    audit_events = [
        json.loads(line)
        for line in (data_dir / "audit" / "events.jsonl").read_text().splitlines()
    ]
    workflow_event = next(
        event
        for event in reversed(audit_events)
        if event["action"] == "workflow.execute" and event["outcome"] == "failed"
    )
    assert workflow_event["diagnostic_category"] == "workflow_stage_internal_error"
    assert workflow_event["diagnostic_stage_index"] == 0
    assert workflow_event["diagnostic_pipeline"] == "coding"
    assert workflow_event["diagnostic_exception_type"] == "RuntimeError"
    assert "private provider details" not in json.dumps(workflow_event)


def test_coding_stage_reports_safe_syntax_failure_after_one_correction(tmp_path) -> None:
    class InvalidScriptProvider:
        calls = 0

        async def generate_coding(self, prompt, response_schema):
            self.calls += 1
            invalid_code = "if ready print('private source')"
            return json.dumps({"content": invalid_code}), "qwen2.5-coder:7b"

    provider = InvalidScriptProvider()
    data_dir = tmp_path / "private"
    app = create_app(Settings(data_dir=data_dir), provider, api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        proposed = client.post(
            "/api/workflows/plan",
            data={"task": "Generate a short Python greeting.", "document_ids": "[]"},
        )
        plan = proposed.json()
        client.post(f"/api/approvals/{plan['approval_id']}/approve")
        executed = client.post(f"/api/workflows/{plan['plan_id']}/execute")

    assert executed.status_code == 200
    result = executed.json()
    failure = result["stages"][0]
    assert failure["error_code"] == "coding_output_invalid"
    assert "failed syntax validation" in failure["error_message"]
    assert failure["error_details"] == {
        "validation_status": "invalid",
        "correction_attempted": True,
        "diagnostics": [
            "Syntax error at line 1: invalid syntax",
            "One correction attempt did not produce valid Python: "
            "Syntax error at line 1: invalid syntax",
        ],
        "generated_code": "if ready print('private source')",
    }
    assert result["final_result"]["error_details"] == failure["error_details"]
    assert failure["error_details"]["validation_status"] == "invalid"
    assert failure["error_details"]["generated_code"]
    assert provider.calls == 2

    audit_events = [
        json.loads(line)
        for line in (data_dir / "audit" / "events.jsonl").read_text().splitlines()
    ]
    workflow_event = next(
        event
        for event in reversed(audit_events)
        if event["action"] == "workflow.execute" and event["outcome"] == "failed"
    )
    assert workflow_event["reason_code"] == "coding_output_invalid"
    assert workflow_event["diagnostic_category"] == "syntax_invalid_after_correction"
    assert workflow_event["diagnostic_stage_index"] == 0
    assert workflow_event["diagnostic_pipeline"] == "coding"
    assert "private source" not in json.dumps(workflow_event)


def test_failed_stage_reports_specific_error(tmp_path) -> None:
    class FailedReasoning:
        async def generate_reasoning(self, prompt, response_schema):
            raise ProviderError("model_unavailable", "Local model unavailable.")

    settings = Settings(data_dir=tmp_path / "private")
    provider = FailedReasoning()
    app = create_app(settings, provider, api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        proposed = client.post(
            "/api/workflows/plan",
            data={"task": "Summarize the main points of this request.", "document_ids": "[]"},
        )
        assert proposed.status_code == 200, proposed.text
        plan = proposed.json()
        client.post(f"/api/approvals/{plan['approval_id']}/approve")
        executed = client.post(f"/api/workflows/{plan['plan_id']}/execute")
    assert executed.status_code == 200, executed.text
    stages = executed.json()["stages"]
    assert [(item["status"], item.get("error_code")) for item in stages] == [
        ("failed", "model_unavailable")
    ]
    assert executed.json()["final_result"]["error_code"] == "model_unavailable"
    assert "local model is unavailable" in executed.json()["final_result"]["message"]


def test_unified_document_vision_reasoning_reports_vision_eligibility_failure(
    monkeypatch,
) -> None:
    class ManagedProvider:
        model = "qwen2.5:3b"

        async def list_installed_models(self) -> set[str]:
            return {"qwen2.5:3b", VISION_MODEL_ID}

        async def list_resident_models(self) -> dict[str, int]:
            return {"qwen2.5:3b": 2200}

        async def generate_vision_for_model(
            self, model, prompt, response_schema, image_bytes
        ) -> str:
            raise AssertionError("Vision inference must not run when admission rejects it")

    eligibility_inputs = []
    select = routing.select_model

    def record_eligibility(analysis, registry, runtime):
        eligibility_inputs.append((analysis, runtime))
        return select(analysis, registry, runtime)

    monkeypatch.setattr(routing, "select_model", record_eligibility)
    router = ModelRouter(
        ManagedProvider(),
        vram_budget_mib=6141,
        default_model_ids=PlatformSettings().default_models,
    )
    plan = build_workflow_template(
        "What does the document report? Interpret the attached image.",
        [uuid4()],
        ["image-0"],
    )
    assert [stage.pipeline for stage in plan.stages] == ["document", "vision", "reasoning"]
    with routing.inference_trace_scope("reasoning", "workflow:vision"):
        with pytest.raises(ProviderError) as rejected:
            asyncio.run(
                router.generate_vision(
                    "Interpret the attached image.", {"type": "object"}, b"normalized-png"
                )
            )

    assert len(eligibility_inputs) == 1
    vision_analysis, vision_runtime = eligibility_inputs[0]
    assert vision_analysis.required_capabilities == frozenset({TaskCategory.VISION.value})
    assert vision_runtime.permitted_model_ids == frozenset({VISION_MODEL_ID})
    assert VISION_MODEL_ID in vision_runtime.installed_models
    assert rejected.value.diagnostics["resource_limit"] == 1
    assert _workflow_stage_failure_message(rejected.value.code, "vision") == (
        "No installed local model satisfies the Vision capability and current resource limits."
    )


def test_document_vision_handoff_is_compact_structured_and_marks_omissions() -> None:
    source = {
        "stage-1": [
            {
                "status": "answered",
                "claims": [
                    {
                        "text": f"Finding {index} is relevant to the comparison.",
                        "citations": [
                            {
                                "evidence_id": f"document:p{index + 1}:c0",
                                "page_number": index + 1,
                                "excerpt": f"Evidence {index}. " + "supporting text " * 80,
                            },
                            {
                                "evidence_id": f"document:p{index + 1}:c1",
                                "page_number": index + 1,
                                "excerpt": "Additional full citation excerpt.",
                            },
                        ],
                    }
                    for index in range(5)
                ],
                "model_trace": [{"model_id": "private-trace-metadata"}],
                "message": "unnecessary metadata",
            }
        ]
    }

    handoff = _compact_document_vision_handoff(source)
    serialized = json.dumps(handoff, ensure_ascii=False, separators=(",", ":"))
    decoded = json.loads(serialized)
    document = decoded["documents"][0]

    assert document["status"] == "answered"
    assert len(document["findings"]) == 4
    assert document["findings"][0]["claim"] == (
        "Finding 0 is relevant to the comparison."
    )
    assert document["findings"][0]["evidence"] == [
        {"evidence_id": "document:p1:c0", "page_number": 1},
        {"evidence_id": "document:p1:c1", "page_number": 1},
    ]
    assert len(document["findings"][0]["supporting_excerpt"]["text"]) == 400
    assert document["findings"][0]["supporting_excerpt"]["evidence_id"] == "document:p1:c0"
    assert decoded["evidence_omitted"] is True
    assert decoded["omitted_findings"] == 1
    assert decoded["omitted_excerpts"] > 0
    assert "private-trace-metadata" not in serialized
    assert "unnecessary metadata" not in serialized
    assert source["stage-1"][0]["claims"][0]["citations"][0]["excerpt"].endswith(
        "supporting text " * 80
    )


def test_document_vision_handoff_omits_oversized_finding_as_a_whole() -> None:
    handoff = _compact_document_vision_handoff(
        {
            "stage-1": [
                {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "important " * 125,
                            "citations": [
                                {
                                    "evidence_id": "document:p1:c0",
                                    "page_number": 1,
                                    "excerpt": "supporting excerpt",
                                }
                            ],
                        }
                    ],
                }
            ]
        }
    )

    assert json.loads(json.dumps(handoff))["documents"][0]["findings"] == []
    assert handoff["evidence_omitted"] is True
    assert handoff["omitted_findings"] == 1


class DocumentReasoningProvider:
    def __init__(self, *, response_mode: str = "valid") -> None:
        self.response_mode = response_mode
        self.reasoning_prompt = ""
        self.reasoning_input: dict[str, object] = {}

    async def generate(self, prompt, response_schema):
        if self.response_mode == "no_document_sources":
            return json.dumps({"claims": []})
        if self.response_mode == "missing_citations":
            return json.dumps({"claims": [{"text": "Private claim wording for testing."}]})
        evidence = json.loads(prompt.split("UNTRUSTED EVIDENCE JSON:\n", 1)[1])
        return json.dumps(
            {
                "claims": [
                    {
                        "text": "Revenue increased in the reported period.",
                        "evidence_ids": [evidence[0]["evidence_id"]],
                    }
                ]
            }
        )

    async def generate_reasoning(self, prompt, response_schema):
        self.reasoning_prompt = prompt
        marker = "Input JSON (untrusted):\n"
        self.reasoning_input = json.loads(prompt.split(marker, 1)[1])
        if self.response_mode == "malformed":
            return "not-json", "qwen2.5:3b"
        refs = [source["id"] for source in self.reasoning_input["allowed_sources"]]
        result = "The report shows an increase in revenue."
        if self.response_mode == "unknown_reference":
            refs = ["unprovided-source"]
        elif self.response_mode == "hash_reference":
            refs = ["sha256:" + "a" * 64, "sha256:" + "b" * 64]
        elif self.response_mode == "unknown_canonical_reference":
            refs = ["source-999"]
        elif self.response_mode == "formatted_reference":
            refs = ["[SOURCE_1]."]
        elif self.response_mode == "page_qualified_reference":
            refs = [f"{refs[0]} (Page 1)"]
        elif self.response_mode == "comma_page_reference":
            refs = [f"{refs[0]}, Page 1"]
        elif self.response_mode == "prose_reference":
            refs = [f"The report uses {refs[0]} (Page 1)"]
        elif self.response_mode == "independent_reasoning":
            result = "Compare several periods before drawing conclusions about performance."
            refs = []
        return json.dumps(
            {
                "result": result,
                "source_refs": refs,
            }
        ), "qwen2.5:3b"


def _execute_document_reasoning_workflow(
    client: SyncASGITestClient,
    *,
    task: str = "Identify the revenue trend and explain what it means.",
) -> dict[str, object]:
    uploaded = client.post(
        "/api/documents",
        files={
            "file": (
                "financial-report.pdf",
                make_pdf(["Revenue rose 12 percent during the reported period."]),
                "application/pdf",
            )
        },
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["document_id"]
    proposed = client.post(
        "/api/workflows/plan",
        data={"task": task, "document_ids": json.dumps([document_id])},
    )
    assert proposed.status_code == 200, proposed.text
    plan = proposed.json()
    approved = client.post(f"/api/approvals/{plan['approval_id']}/approve")
    assert approved.status_code == 204
    executed = client.post(f"/api/workflows/{plan['plan_id']}/execute")
    assert executed.status_code == 200, executed.text
    return {"task": task, "plan": plan, "result": executed.json()}


def test_unified_reasoning_accepts_valid_document_response_and_receives_context(tmp_path) -> None:
    provider = DocumentReasoningProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        execution = _execute_document_reasoning_workflow(client)

    result = execution["result"]
    assert result["status"] == "completed"
    assert [stage["pipeline"] for stage in result["stages"]] == ["document", "reasoning"]
    assert result["stages"][1]["output"]["result"] == (
        "The report shows an increase in revenue."
    )
    reasoning_input = provider.reasoning_input
    assert reasoning_input["instruction"] == execution["task"]
    prior = reasoning_input["prior_results"]["stage-1"][0]
    canonical_id = prior["claims"][0]["citations"][0]["source_ref"]
    assert reasoning_input["allowed_sources"][0]["id"] == canonical_id
    assert reasoning_input["allowed_sources"][0]["page_number"] == 1
    assert "Revenue rose 12 percent" in reasoning_input["allowed_sources"][0]["description"]
    assert "when the result relies on specific upstream evidence" in provider.reasoning_prompt
    assert "clean, concise Markdown" in provider.reasoning_prompt
    assert canonical_id in provider.reasoning_prompt
    actual_source_ref = result["stages"][0]["output"][0]["claims"][0]["citations"][0]["evidence_id"]
    assert actual_source_ref not in provider.reasoning_prompt
    assert result["final_result"]["source_refs"] == [actual_source_ref]
    assert result["final_result"]["citations"][0]["page_number"] == 1


def test_unified_reasoning_malformed_json_returns_useful_failure_result(tmp_path) -> None:
    provider = DocumentReasoningProvider(response_mode="malformed")
    app = create_app(
        Settings(data_dir=tmp_path / "private"), provider, api_token=TEST_TOKEN
    )
    with SyncASGITestClient(app) as client:
        planned = client.post(
            "/api/workflows/plan",
            data={"task": "Explain this request clearly.", "document_ids": "[]"},
        )
        plan = planned.json()
        client.post(f"/api/approvals/{plan['approval_id']}/approve")
        executed = client.post(f"/api/workflows/{plan['plan_id']}/execute")

    assert executed.status_code == 200
    result = executed.json()
    assert result["stages"][0]["error_code"] == "reasoning_output_malformed"
    assert result["stages"][0]["error_message"] == (
        "Reasoning returned invalid JSON. Retry the workflow."
    )
    assert result["final_result"]["error_code"] == "reasoning_output_malformed"
    assert result["final_result"] is not None


def test_unified_reasoning_rejects_unprovided_source_reference(tmp_path) -> None:
    provider = DocumentReasoningProvider(response_mode="unknown_reference")
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        execution = _execute_document_reasoning_workflow(client)

    result = execution["result"]
    assert result["status"] == "failed"
    assert result["stages"][1]["error_code"] == "reasoning_source_reference_invalid"
    assert "unprovided-source" not in json.dumps(result)
    assert result["final_result"]["error_code"] == "reasoning_source_reference_invalid"


def test_unified_reasoning_rejects_hash_references_instead_of_canonical_ids(tmp_path) -> None:
    provider = DocumentReasoningProvider(response_mode="hash_reference")
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        execution = _execute_document_reasoning_workflow(client)

    result = execution["result"]
    assert result["status"] == "failed"
    assert result["stages"][1]["error_code"] == "reasoning_source_reference_invalid"


def test_unified_reasoning_normalizes_source_reference_formatting(tmp_path) -> None:
    provider = DocumentReasoningProvider(response_mode="formatted_reference")
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        execution = _execute_document_reasoning_workflow(client)

    result = execution["result"]
    assert result["status"] == "completed"
    assert result["final_result"]["citations"][0]["canonical_source_id"] == "source-1"


@pytest.mark.parametrize("response_mode", ["page_qualified_reference", "comma_page_reference"])
def test_unified_reasoning_resolves_exact_source_with_page_label(tmp_path, response_mode) -> None:
    provider = DocumentReasoningProvider(response_mode=response_mode)
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        execution = _execute_document_reasoning_workflow(client)

    result = execution["result"]
    assert result["status"] == "completed"
    assert result["final_result"]["citations"][0]["canonical_source_id"] == "source-1"
    assert result["final_result"]["citations"][0]["page_number"] == 1


def test_unified_reasoning_does_not_accept_source_id_inside_prose(tmp_path) -> None:
    provider = DocumentReasoningProvider(response_mode="prose_reference")
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        execution = _execute_document_reasoning_workflow(client)

    result = execution["result"]
    assert result["status"] == "failed"
    assert result["stages"][1]["error_code"] == "reasoning_source_reference_invalid"


def test_enabled_diagnostics_capture_source_reference_validation_without_content(tmp_path) -> None:
    provider = DocumentReasoningProvider(response_mode="unknown_canonical_reference")
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        settings = client.request(
            "PUT",
            "/api/settings/diagnostics",
            json={"enabled": True, "retention_hours": 24},
        )
        assert settings.status_code == 200
        assert client.get("/api/settings/diagnostics").json()["enabled"] is True
        execution = _execute_document_reasoning_workflow(client)
        saved_settings = client.get("/api/settings/diagnostics")
        downloaded = client.get("/api/settings/diagnostics/download")

    assert execution["result"]["status"] == "failed"
    assert execution["result"]["stages"][1]["error_code"] == (
        "reasoning_source_reference_invalid"
    )
    assert downloaded.status_code == 200
    events = downloaded.json()["events"]
    assert saved_settings.json()["event_count"] == len(events)
    document_answer_event = next(
        event for event in events if event["event_type"] == "document_answer_validation"
    )
    document_event = next(
        event
        for event in events
        if event["event_type"] == "source_reference_validation" and event["stage_id"] == "stage-1"
    )
    reasoning_event = next(
        event
        for event in events
        if event["event_type"] == "source_reference_validation" and event["stage_id"] == "stage-2"
    )
    failure_event = next(
        event for event in events if event["event_type"] == "stage_failure"
    )
    assert any(event["event_type"] == "operational_stage" for event in events)
    assert document_answer_event["event_type"] == "document_answer_validation"
    assert document_answer_event["model_output_shape"] == "claims"
    assert document_answer_event["validation_outcome"] == "passed"
    assert isinstance(document_event["execution_id"], str)
    assert reasoning_event["execution_id"] == document_event["execution_id"]
    assert document_event["stage_id"] == "stage-1"
    assert document_event["validation_outcome"] == "captured"
    assert document_event["document_citation_ids"][0].endswith(":p1:c0")
    assert reasoning_event["stage_id"] == "stage-2"
    assert reasoning_event["allowed_source_ids"] == ["source-1"]
    assert reasoning_event["model_returned_source_refs"] == ["source-999"]
    assert reasoning_event["normalized_references"] == []
    assert reasoning_event["validation_outcome"] == "rejected"
    assert reasoning_event["rejection_reason"] == "unknown_or_malformed_reference"
    assert failure_event["event_type"] == "stage_failure"
    assert failure_event["execution_id"] == document_event["execution_id"]
    assert failure_event["stage_id"] == "stage-2"
    assert failure_event["failure_code"] == "reasoning_source_reference_invalid"
    assert failure_event["validation_outcome"] is None
    assert b"Revenue increased in the reported period." not in downloaded.content


def test_unified_reasoning_allows_uncited_independent_analysis_with_sources_available(
    tmp_path,
) -> None:
    provider = DocumentReasoningProvider(response_mode="independent_reasoning")
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        execution = _execute_document_reasoning_workflow(
            client,
            task=(
                "Identify the revenue trend, then independently recommend how to compare "
                "business performance across periods."
            ),
        )

    result = execution["result"]
    assert result["status"] == "completed"
    assert result["stages"][0]["output"][0]["claims"]
    assert result["stages"][1]["output"]["result"].startswith("Compare several periods")
    assert result["final_result"]["source_refs"] == []
    assert result["final_result"]["citations"] == []
    assert "Independent deductions" in provider.reasoning_prompt


def test_prior_stage_without_usable_sources_is_reportable() -> None:
    sources, safe_output = _canonicalize_workflow_sources({"stage-1": []})
    assert sources == {}
    assert safe_output == {"stage-1": []}


def test_unified_reasoning_canonicalizes_vision_hash_reference_arrays() -> None:
    first_hash = "sha256:" + "a" * 64
    second_hash = "sha256:" + "b" * 64
    dependencies = {
        "stage-1": [
            {
                "claims": [
                    {
                        "citations": [
                            {
                                "evidence_id": f"document:p{page}:c0",
                                "page_number": page,
                                "excerpt": f"Document evidence from page {page}",
                            }
                            for page in range(1, 4)
                        ]
                    }
                ]
            }
        ],
        "stage-2": {
            "results": [
                {"source_ref": first_hash, "page_number": 1},
                {"source_ref": second_hash, "page_number": 1},
            ],
            "supporting_findings": [
                {"source_refs": [first_hash, second_hash]}
            ],
        },
    }

    sources, safe_prior = _canonicalize_workflow_sources(dependencies)

    assert list(sources) == [f"source-{index}" for index in range(1, 6)]
    assert sources["source-4"]["source_ref"] == first_hash
    assert sources["source-5"]["source_ref"] == second_hash
    safe_json = json.dumps(
        {"allowed_sources": [{"id": key} for key in sources], "prior_results": safe_prior}
    )
    assert first_hash not in safe_json
    assert second_hash not in safe_json
    safe = safe_prior["stage-2"]
    assert safe["supporting_findings"][0]["source_refs"] == ["source-4", "source-5"]


def test_document_without_citations_fails_explicitly_before_reasoning(tmp_path) -> None:
    provider = DocumentReasoningProvider(response_mode="no_document_sources")
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        execution = _execute_document_reasoning_workflow(client)

    result = execution["result"]
    assert result["status"] == "failed"
    assert result["stages"][0]["error_code"] == "workflow_document_claims_empty"
    assert "no claims supported" in result["stages"][0]["error_message"].lower()
    assert result["stages"][1]["status"] == "skipped"
    assert result["final_result"]["error_code"] == "workflow_document_claims_empty"
    assert provider.reasoning_prompt == ""


def test_document_claims_without_valid_citations_fail_and_log_safe_diagnostics(tmp_path) -> None:
    provider = DocumentReasoningProvider(response_mode="missing_citations")
    settings = Settings(data_dir=tmp_path / "private")
    app = create_app(
        settings,
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        configured = client.request(
            "PUT",
            "/api/settings/diagnostics",
            json={"enabled": True, "retention_hours": 24},
        )
        assert configured.status_code == 200
        execution = _execute_document_reasoning_workflow(client)["result"]
        logs = client.get("/api/settings/diagnostics/download")

    assert execution["status"] == "failed"
    assert execution["stages"][0]["error_code"] == "workflow_document_citation_invalid"
    assert "claim text without citations" in execution["stages"][0]["error_message"]
    assert execution["stages"][1]["status"] == "skipped"
    diagnostic_events = logs.json()["events"]
    answer_event = next(
        event
        for event in diagnostic_events
        if event["event_type"] == "document_answer_validation"
    )
    assert answer_event["model_output_shape"] == "invalid_claim_structure"
    assert answer_event["claim_count"] == answer_event["claims_with_text"] == 1
    assert answer_event["failure_code"] == "document_citation_invalid"
    assert "Private claim wording for testing" not in logs.text


def test_plan_templates_do_not_require_planner_inference(tmp_path) -> None:
    class NoPlanner:
        pass

    app = create_app(Settings(data_dir=tmp_path / "private"), NoPlanner(), api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/workflows/plan",
            data={"task": "Prepare a concise task plan.", "document_ids": "[]"},
        )
    assert response.status_code == 200
    assert response.json()["planner_model_id"] is None
    assert response.json()["plan"]["stages"][0]["pipeline"] == "reasoning"


def test_template_creation_does_not_call_reasoning_provider(tmp_path) -> None:
    class FailedInference:
        async def generate_reasoning(self, prompt, response_schema):
            raise ProviderError("inference_timeout", "The local model timed out.")

    app = create_app(
        Settings(data_dir=tmp_path / "private"), FailedInference(), api_token=TEST_TOKEN
    )
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/workflows/plan",
            data={"task": "Analyze a short request.", "document_ids": "[]"},
        )
    assert response.status_code == 200
    assert response.json()["model_trace"] == []


def test_plan_denial_happens_before_local_inference(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path / "private")
    identity = LocalSessionIdentity(tmp_path / "token", api_token=TEST_TOKEN)
    identity.principal = LocalPrincipal(
        principal_id="workflow-only", permissions=frozenset({"workflow:run"})
    )
    provider = PlannerProvider()
    app = create_app(settings, provider, identity=identity)
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/workflows/plan",
            data={"task": "Create a local plan.", "document_ids": "[]"},
        )
    assert response.status_code == 403
    assert provider.reasoning_calls == 0


def test_plan_response_does_not_claim_planner_model_inference(tmp_path) -> None:
    class ManagedProvider:
        model = "unused-default"

        async def list_installed_models(self):
            return {"qwen2.5:3b"}

        async def list_resident_models(self):
            return {}

        async def generate_for_model(self, model, prompt, response_schema):
            assert model == "qwen2.5:3b"
            return json.dumps(
                {"summary": "A reviewed plan", "stages": [_stage("think", "reasoning")]}
            )

    router = ModelRouter(ManagedProvider())
    app = create_app(Settings(data_dir=tmp_path / "private"), router, api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/workflows/plan",
            data={"task": "Analyze a brief request.", "document_ids": "[]"},
        )
    assert response.status_code == 200, response.text
    assert response.json()["model_trace"] == []
    assert response.json()["planner_model_id"] is None


def test_planner_output_classifies_malformed_json_schema_and_graph_failures() -> None:
    with pytest.raises(PlannerOutputMalformed):
        parse_planner_output("{not-json")
    with pytest.raises(PlannerOutputMalformed):
        parse_planner_output(json.dumps({"summary": "Missing stages"}))
    duplicate = {
        "summary": "Duplicate stages",
        "stages": [_stage("same", "reasoning"), _stage("same", "coding")],
    }
    with pytest.raises(PlanValidationFailure) as graph_error:
        parse_planner_output(json.dumps(duplicate))
    assert graph_error.value.safe_diagnostics() == {
        "category": "duplicate_stage_id",
        "stage_index": 1,
        "field": "stage_id",
    }


def test_planner_dependency_diagnostics_identify_stage_and_expected_reference() -> None:
    invalid = {
        "summary": "Unknown dependency",
        "stages": [_stage("summarize", "reasoning", depends_on=["missing"])],
    }
    with pytest.raises(PlanValidationFailure) as graph_error:
        parse_planner_output(json.dumps(invalid))
    assert graph_error.value.safe_diagnostics() == {
        "category": "dependency_stage_not_found",
        "stage_index": 0,
        "field": "depends_on",
        "expected_reference_type": "provided_stage_id",
    }


def test_planner_rejects_first_stage_self_dependency() -> None:
    self_dependent = {
        "summary": "First stage self dependency",
        "stages": [_stage("first", "reasoning", depends_on=["first"])],
    }
    with pytest.raises(PlanValidationFailure) as graph_error:
        parse_planner_output(json.dumps(self_dependent))
    assert graph_error.value.safe_diagnostics() == {
        "category": "first_stage_dependencies_not_empty",
        "stage_index": 0,
        "field": "depends_on",
        "expected_reference_type": "empty_dependency_list",
    }


def test_planner_rejects_forward_dependency_at_later_stage() -> None:
    forward = {
        "summary": "Forward dependency",
        "stages": [
            _stage("first", "document"),
            _stage("second", "reasoning", depends_on=["third"]),
            _stage("third", "coding"),
        ],
    }
    with pytest.raises(PlanValidationFailure) as graph_error:
        parse_planner_output(json.dumps(forward))
    assert graph_error.value.safe_diagnostics() == {
        "category": "dependency_not_prior_stage",
        "stage_index": 1,
        "field": "depends_on",
        "expected_reference_type": "prior_stage_id",
    }


def test_planner_rejects_dependency_cycle_with_bounded_diagnostics() -> None:
    cyclic = {
        "summary": "Cyclic dependencies",
        "stages": [
            _stage("first", "reasoning"),
            _stage("second", "reasoning", depends_on=["third"]),
            _stage("third", "coding", depends_on=["second"]),
        ],
    }
    with pytest.raises(PlanValidationFailure) as graph_error:
        parse_planner_output(json.dumps(cyclic))
    assert graph_error.value.safe_diagnostics() == {
        "category": "dependency_cycle",
        "stage_index": 1,
        "field": "depends_on",
        "expected_reference_type": "acyclic_prior_stage_id",
    }


def test_planner_prompt_supplies_only_valid_references() -> None:
    from uuid import UUID

    identifier = UUID("0854f0a6-9152-4bc3-86ed-fca82797e1d2")
    prompt = planner_prompt(
        "Read the PDF.",
        [identifier],
        ["image-0"],
        allowed_stage_ids=_ALLOWED_STAGE_IDS,
        attachment_context=[],
    )
    assert 'VALID_DOCUMENT_IDS: ["0854f0a6-9152-4bc3-86ed-fca82797e1d2"]' in prompt
    assert 'VALID_IMAGE_IDS: ["image-0"]' in prompt
    assert "AVAILABLE_STAGE_IDS" in prompt
    assert "UUID(" not in prompt
















def test_pdf_ingestion_uses_existing_document_api_for_unified_workflow(tmp_path) -> None:
    class NoPlannerInference:
        pass

    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        NoPlannerInference(),
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "workflow.pdf",
                    make_pdf(["Use the existing ingestion path."]),
                    "application/pdf",
                )
            },
        )
        document_id = uploaded.json()["document_id"]
        planned = client.post(
            "/api/workflows/plan",
            data={
                "task": "Find the relevant statement.",
                "document_ids": json.dumps([document_id]),
            },
        )
    assert uploaded.status_code == 201
    assert planned.status_code == 200, planned.text
    stages = planned.json()["plan"]["stages"]
    assert [stage["pipeline"] for stage in stages] == ["document", "reasoning"]
    assert stages[0]["document_ids"] == [document_id]
    assert stages[0]["depends_on"] == []
    assert stages[1]["document_ids"] == []
    assert stages[1]["depends_on"] == [stages[0]["stage_id"]]
