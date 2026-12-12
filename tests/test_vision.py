from __future__ import annotations

import asyncio
import json
import logging

import pymupdf
import pytest

import apps.api.sovereign_api.main as api_main
from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from core.control_plane.identity import LocalPrincipal, LocalSessionIdentity
from core.document_ai.image_validation import ValidatedImage
from core.document_ai.vision import (
    VisionTask,
    VisionTaskKind,
    analyze_image,
    analyze_images_together,
    source_reference,
)
from core.inference.provider import InferenceMetrics, ProviderError
from core.inference.routing import ModelRouter
from tests.helpers import TEST_TOKEN, SyncASGITestClient


class FakeImageValidator:
    def __init__(self) -> None:
        self.calls = 0

    async def validate(self, content: bytes) -> ValidatedImage:
        self.calls += 1
        assert content in {b"PRIVATE_PIXEL_BYTES", b"PRIVATE_PIXEL_BYTES_2"}
        normalized = b"\x89PNG\r\n\x1a\nnormalized"
        if content.endswith(b"_2"):
            normalized += b"-second"
        return ValidatedImage(normalized, 640, 480)


class FakeVisionProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.prompt = ""
        self.prompts: list[str] = []
        self.image = b""
        self.schema: dict[str, object] = {}

    async def generate_vision(
        self, prompt: str, response_schema: dict[str, object], image_bytes: bytes
    ) -> tuple[str, str]:
        self.calls += 1
        self.prompt = prompt
        self.prompts.append(prompt)
        self.image = image_bytes
        self.schema = response_schema
        if isinstance(image_bytes, (tuple, list)):
            assert len(image_bytes) == 2
            assert "final_answer" in response_schema["properties"]
            return (json.dumps({
                "final_answer": (
                    "The heatmap peaks in Cell 4, while the Pareto chart shows press "
                    "failure causes 42 hours of downtime; together they point to "
                    "prioritising Cell 4 press reliability."
                ),
                "findings": [
                    {
                        "finding_id": "finding-1",
                        "statement": "Cell 4 has the hottest defect zone.",
                        "value": "Cell 4",
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": [1],
                    },
                    {
                        "finding_id": "finding-2",
                        "statement": "Press failure is the largest downtime cause.",
                        "value": "42 hours",
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": [2],
                    },
                ],
                "conflicts": [],
                "unresolved": [{
                    "description": (
                        "The chart does not show whether these events occurred in the same period."
                    ),
                    "image_indices": [1, 2],
                }],
            }), "qwen3-vl:2b-instruct-q4_K_M")
        assert "description" in response_schema["properties"]
        return (
            json.dumps(
                {
                    "description": "A process diagram with two connected vessels.",
                    "answer": "Flow proceeds from the left vessel to the right vessel.",
                    "observations": [
                        {
                            "kind": "relation",
                            "description": "An arrow connects the two vessels.",
                            "region": "center",
                        }
                    ],
                    "ambiguities": [],
                }
            ),
            "qwen3-vl:2b-instruct-q4_K_M",
        )


def test_visual_question_api_audits_authorization_and_returns_structured_provenance(
    tmp_path,
) -> None:
    settings = Settings(data_dir=tmp_path / "private-data")
    validator = FakeImageValidator()
    provider = FakeVisionProvider()
    app = create_app(settings, provider, api_token=TEST_TOKEN, image_validator=validator)
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/vision/analyze",
            data={"task_kind": "visual_question", "question": "What does the arrow show?"},
            files={"file": ("diagram.png", b"PRIVATE_PIXEL_BYTES", "image/png")},
        )

    assert response.status_code == 200
    body = response.json()
    result = body["results"][0]
    assert result["task_kind"] == "visual_question"
    assert result["answer"].startswith("Flow proceeds")
    assert result["source_ref"] == source_reference(b"\x89PNG\r\n\x1a\nnormalized")
    assert result["model_id"] == "qwen3-vl:2b-instruct-q4_K_M"
    assert "Choose structure from the information" in provider.prompt
    assert "not from whether the user requests a format" in provider.prompt
    assert "Use numbered lists only for sequential steps or ordered procedures" in provider.prompt
    assert "Use concise headings" in provider.prompt
    assert "paragraphs for continuous explanations" in provider.prompt
    assert "inside bold markers" in provider.prompt
    assert "For numerical answers, use no numbered-list prefixes" in provider.prompt
    assert result["grounding_status"] == "model_output_unverified"
    assert result["image_index"] == 1 and result["image_count"] == 1
    assert result["page_number"] is None
    assert provider.image == b"\x89PNG\r\n\x1a\nnormalized"
    assert "untrusted content" in provider.prompt
    assert "answer" in provider.schema["required"]
    assert body["final_answer"] is None
    assert provider.calls == 1

    audit = (settings.data_dir / "audit" / "events.jsonl").read_text()
    assert '"action":"vision.analyze"' in audit
    assert "PRIVATE_PIXEL_BYTES" not in audit


def test_vision_api_jointly_analyzes_heatmap_and_pareto_with_source_mapping(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path / "private-data")
    validator = FakeImageValidator()
    provider = FakeVisionProvider()
    app = create_app(settings, provider, api_token=TEST_TOKEN, image_validator=validator)
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/vision/analyze",
            data={"task_kind": "description"},
            files=[
                ("files", ("first.png", b"PRIVATE_PIXEL_BYTES", "image/png")),
                ("files", ("second.png", b"PRIVATE_PIXEL_BYTES_2", "image/png")),
            ],
        )
    assert response.status_code == 200, response.text
    body = response.json()
    results = body["results"]
    assert [(item["image_index"], item["image_count"]) for item in results] == [(1, 2), (2, 2)]
    assert results[0]["task_id"] != results[1]["task_id"]
    assert "Inspect all 2 supplied images" in provider.prompts[0]
    assert "Set answer_critical=true for each finding needed" in provider.prompts[0]
    assert "ensure its claim appears in final_answer" in provider.prompts[0]
    assert "value field is optional for qualitative findings" in provider.prompts[0]
    assert "For explicit numerical requests, include the numeric answer" in provider.prompts[0]
    assert "unavailable with value=null" in provider.prompts[0]
    assert "a single image index is valid" in provider.prompts[0]
    assert (
        "If no genuine cross-image contradiction exists, return an empty conflicts list."
        in provider.prompts[0]
    )
    assert "Choose structure from the information" in provider.prompts[0]
    assert "multiple distinct observations, findings, features, or items" in provider.prompts[0]
    assert "tables only for structured comparisons" in provider.prompts[0]
    assert "group by image or analytical category" in provider.prompts[0]
    assert "For numerical answers, use no numbered-list prefixes" in provider.prompts[0]
    assert "inside bold markers (for example **17.4%**)" in provider.prompts[0]
    assert "Cell 4" in body["final_answer"] and "downtime" in body["final_answer"]
    assert provider.calls == 1
    assert provider.image == (
        b"\x89PNG\r\n\x1a\nnormalized",
        b"\x89PNG\r\n\x1a\nnormalized-second",
    )
    assert body["images_analyzed"] == [1, 2]
    assert body["images_used"] == [1, 2]
    assert body["supporting_findings"][0]["source_refs"] == [results[0]["source_ref"]]
    assert body["supporting_findings"][1]["source_refs"] == [results[1]["source_ref"]]
    assert body["unresolved_information"][0]["image_indices"] == [1, 2]


def test_standalone_vision_does_not_call_document_hybrid_retrieval(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    class RetrievalSpy:
        def __init__(self, *args, **kwargs):
            pass

        async def index_document(self, *args, **kwargs):
            calls.append("index")

        async def retrieve(self, *args, **kwargs):
            calls.append("retrieve")
            return []

        def delete_document(self, *args, **kwargs):
            calls.append("delete")

    monkeypatch.setattr(api_main, "HybridRetriever", RetrievalSpy)
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        FakeVisionProvider(),
        api_token=TEST_TOKEN,
        image_validator=FakeImageValidator(),
    )
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/vision/analyze",
            data={"task_kind": "visual_question", "question": "What is shown?"},
            files={"file": ("image.png", b"PRIVATE_PIXEL_BYTES", "image/png")},
        )

    assert response.status_code == 200
    assert calls == []


def test_vision_rejects_more_than_four_images_before_preprocessing(tmp_path) -> None:
    validator = FakeImageValidator()
    provider = FakeVisionProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        provider,
        api_token=TEST_TOKEN,
        image_validator=validator,
    )
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/vision/analyze",
            data={"task_kind": "description"},
            files=[
                ("files", (f"image-{index}.png", b"PRIVATE_PIXEL_BYTES", "image/png"))
                for index in range(5)
            ],
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "vision_image_count_invalid"
    assert validator.calls == 0
    assert provider.calls == 0


def test_vision_authorization_denial_happens_before_image_validation_or_inference(tmp_path) -> None:
    identity = LocalSessionIdentity(tmp_path / "token", api_token=TEST_TOKEN)
    identity.principal = LocalPrincipal(principal_id="test", permissions=frozenset())
    validator = FakeImageValidator()
    provider = FakeVisionProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        provider,
        identity=identity,
        image_validator=validator,
    )
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/vision/analyze",
            data={"task_kind": "description"},
            files={"file": ("image.png", b"PRIVATE_PIXEL_BYTES", "image/png")},
        )
    assert response.status_code == 403
    assert validator.calls == 0
    assert provider.calls == 0
    audit = (tmp_path / "private-data" / "audit" / "events.jsonl").read_text()
    assert '"action":"vision.analyze"' in audit
    assert '"outcome":"denied"' in audit


def test_vision_api_returns_no_eligible_model_without_text_fallback(tmp_path) -> None:
    class TextOnlyManagedProvider:
        model = "qwen2.5:3b"

        def __init__(self) -> None:
            self.text_calls = 0
            self.vision_calls = 0

        async def list_installed_models(self) -> set[str]:
            return {"qwen2.5:3b", "qwen3-vl:2b-instruct-q4_K_M"}

        async def list_resident_models(self) -> dict[str, int]:
            return {}

        async def generate_for_model(self, model, prompt, response_schema) -> str:
            self.text_calls += 1
            return "unexpected text fallback"

        async def generate_vision_for_model(
            self, model, prompt, response_schema, image_bytes
        ) -> str:
            self.vision_calls += 1
            return "unexpected vision call"

    managed = TextOnlyManagedProvider()
    router = ModelRouter(managed, permitted_model_ids=frozenset({"qwen2.5:3b"}))
    validator = FakeImageValidator()
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        router,
        api_token=TEST_TOKEN,
        image_validator=validator,
    )
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/vision/analyze",
            data={"task_kind": "description"},
            files={"file": ("diagram.png", b"PRIVATE_PIXEL_BYTES", "image/png")},
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "no_eligible_model"
    assert managed.text_calls == 0
    assert managed.vision_calls == 0


def test_joint_vision_json_failure_logs_only_safe_completion_metadata(tmp_path, caplog) -> None:
    malformed_response = '{"final_answer":"' + ("x" * 10_954)

    class MalformedMetricsProvider:
        def __init__(self) -> None:
            self.last_metrics = InferenceMetrics(
                wall_seconds=1.0,
                prompt_tokens=5279,
                generated_tokens=2913,
                done=True,
                done_reason="length",
                response_chars=len(malformed_response),
            )

        async def generate_vision(self, prompt, response_schema, image_bytes):
            return malformed_response, "qwen3-vl:2b-instruct-q4_K_M"

    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        MalformedMetricsProvider(),
        api_token=TEST_TOKEN,
        image_validator=FakeImageValidator(),
    )
    with caplog.at_level(logging.WARNING, logger="sovereignai.api"):
        with SyncASGITestClient(app) as client:
            response = client.post(
                "/api/vision/analyze",
                data={
                    "task_kind": "visual_question",
                    "question": (
                        "Identify the highest defect-rate cell in the heatmap and the two "
                        "largest downtime causes. Calculate the combined share of the top two "
                        "downtime causes."
                    ),
                },
                files=[
                    ("files", ("first.png", b"PRIVATE_PIXEL_BYTES", "image/png")),
                    ("files", ("second.png", b"PRIVATE_PIXEL_BYTES_2", "image/png")),
                ],
            )

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "vision_output_invalid"
    diagnostics = error["diagnostics"]
    assert diagnostics["response_chars"] == 10971
    assert 0 <= diagnostics["json_error_position"] <= len(malformed_response)
    assert diagnostics["json_error_line"] == 1
    assert diagnostics["json_error_column"] > 0
    log = caplog.text
    assert "validation_category=model_json_malformed" in log
    assert "provider_done=True" in log
    assert "provider_done_reason=length" in log
    assert "prompt_eval_count=5279" in log
    assert "eval_count=2913" in log
    assert "response_chars=10971" in log
    assert "x" * 80 not in log
    assert "PRIVATE_PIXEL_BYTES" not in log


def test_structured_vision_task_preserves_source_and_page_for_future_orchestration() -> None:
    task = VisionTask(
        task_id="m15-vision-step-1",
        task_kind=VisionTaskKind.CHART_INTERPRETATION,
        source_ref="sha256:" + "a" * 64,
        source_document_id="doc-opaque-id",
        page_number=7,
    )
    provider = FakeVisionProvider()
    result = asyncio.run(
        analyze_image(
            task,
            normalized_png=b"\x89PNG\r\n\x1a\nnormalized",
            width=640,
            height=480,
            provider=provider,
        )
    )
    assert result.source_document_id == "doc-opaque-id"
    assert result.page_number == 7
    assert result.task_kind is VisionTaskKind.CHART_INTERPRETATION
    assert result.model_id == "qwen3-vl:2b-instruct-q4_K_M"


def test_chart_focus_question_requires_a_structured_answer() -> None:
    task = VisionTask(
        task_id="chart-question-1",
        task_kind=VisionTaskKind.CHART_INTERPRETATION,
        question="Which month has the highest water use?",
        source_ref="sha256:" + "b" * 64,
    )
    provider = FakeVisionProvider()
    result = asyncio.run(
        analyze_image(
            task,
            normalized_png=b"\x89PNG\r\n\x1a\nnormalized",
            width=640,
            height=480,
            provider=provider,
        )
    )
    assert "answer" in provider.schema["required"]
    assert result.answer == "Flow proceeds from the left vessel to the right vessel."


def test_joint_vision_rejects_a_value_marked_unavailable_and_duplicate_uncertainty() -> None:
    from core.inference.provider import ProviderError

    class InconsistentProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            return (json.dumps({
                "final_answer": "The line is 42 hours, but the value is unavailable.",
                "findings": [{
                    "finding_id": "finding-1",
                    "statement": "Downtime is 42 hours.",
                    "value": "42 hours",
                    "answer_critical": True,
                    "evidence_status": "unavailable",
                    "image_indices": [1],
                }],
                "conflicts": [],
                "unresolved": [
                    {"description": "Exact weekly total is not shown.", "image_indices": [1]},
                    {"description": "  EXACT weekly total is not shown. ", "image_indices": [1]},
                ],
            }), "qwen3-vl:2b-instruct-q4_K_M")

    tasks = [
        VisionTask(
            task_id="joint-1",
            task_kind=VisionTaskKind.CHART_INTERPRETATION,
            question="What is downtime?",
            source_ref=source_reference(b"one"),
            image_index=1,
            image_count=2,
        ),
        VisionTask(
            task_id="joint-2",
            task_kind=VisionTaskKind.CHART_INTERPRETATION,
            question="What is downtime?",
            source_ref=source_reference(b"two"),
            image_index=2,
            image_count=2,
        ),
    ]
    with pytest.raises(ProviderError) as error:
        asyncio.run(analyze_images_together(
            tasks, normalized_pngs=[b"one", b"two"], dimensions=[(20, 20), (20, 20)],
            provider=InconsistentProvider(),
        ))
    assert error.value.code == "vision_output_invalid"


def test_joint_vision_answers_independent_question_parts_from_relevant_images() -> None:
    class IndependentImagesProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            self.prompt = prompt
            return (json.dumps({
                "final_answer": (
                    "The chart peaks in March (Image 1), and the valve is labeled V-2 (Image 2)."
                ),
                "findings": [
                    {
                        "finding_id": "finding-1",
                        "statement": "The chart peaks in March.",
                        "value": "March",
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": [1],
                    },
                    {
                        "finding_id": "finding-2",
                        "statement": "The valve label is V-2.",
                        "value": "V-2",
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": [2],
                    },
                ],
                "conflicts": [],
                "unresolved": [],
            }), "qwen3-vl:2b-instruct-q4_K_M")

    tasks = [
        VisionTask(
            task_id=f"independent-{index}",
            task_kind=VisionTaskKind.VISUAL_QUESTION,
            question="Which month is the peak, and what is the valve label?",
            source_ref=source_reference(f"independent-image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    provider = IndependentImagesProvider()
    draft, results, _ = asyncio.run(analyze_images_together(
        tasks,
        normalized_pngs=[b"one", b"two"],
        dimensions=[(20, 20), (20, 20)],
        provider=provider,
    ))

    assert [finding.image_indices for finding in draft.findings] == [[1], [2]]
    assert "March (Image 1)" in draft.final_answer
    assert "V-2 (Image 2)" in draft.final_answer
    assert results[0].source_ref == tasks[0].source_ref
    assert results[1].source_ref == tasks[1].source_ref
    assert "evaluate each image independently" in provider.prompt.casefold()
    assert "Use unresolved only for requested information" in provider.prompt


def test_two_image_visual_question_uses_concise_schema_and_keeps_critical_evidence() -> None:
    class TargetedQuestionProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            self.prompt = prompt
            self.schema = response_schema
            self.images = image_bytes
            return json.dumps({
                "final_answer": (
                    "Cell 4 has the highest defect rate (Image 1). The largest downtime causes "
                    "are maintenance delays (31%) and bearing failure (24%); together they "
                    "account for 55% (Image 2)."
                ),
                "findings": [
                    {
                        "finding_id": "finding-1",
                        "statement": "Highest defect-rate cell.",
                        "value": "Cell 4",
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": [1],
                    },
                    {
                        "finding_id": "finding-2",
                        "statement": "Largest downtime cause.",
                        "value": "Maintenance delays, 31%",
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": [2],
                    },
                    {
                        "finding_id": "finding-3",
                        "statement": "Second-largest downtime cause.",
                        "value": "Bearing failure, 24%",
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": [2],
                    },
                    {
                        "finding_id": "finding-4",
                        "statement": "Combined share of the top two causes.",
                        "value": "55%",
                        "answer_critical": True,
                        "evidence_status": "visual_estimate",
                        "image_indices": [2],
                    },
                ],
                "conflicts": [],
                "unresolved": [],
            }), "qwen3-vl:2b-instruct-q4_K_M"

    tasks = [
        VisionTask(
            task_id=f"targeted-{index}",
            task_kind=VisionTaskKind.VISUAL_QUESTION,
            question=(
                "Identify the highest defect-rate cell in the heatmap and the two largest "
                "downtime causes. Calculate the combined share of the top two downtime causes."
            ),
            source_ref=source_reference(f"targeted-image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    provider = TargetedQuestionProvider()
    draft, results, _ = asyncio.run(analyze_images_together(
        tasks,
        normalized_pngs=[b"first-small-png", b"second-small-png"],
        dimensions=[(640, 480), (640, 480)],
        provider=provider,
    ))

    assert "Cell 4" in draft.final_answer and "31%" in draft.final_answer
    assert "24%" in draft.final_answer and "55%" in draft.final_answer
    assert [finding.image_indices for finding in draft.findings] == [[1], [2], [2], [2]]
    assert all(finding.answer_critical for finding in draft.findings)
    assert [result.source_ref for result in results] == [task.source_ref for task in tasks]
    assert "minimum answer-critical findings" in provider.prompt
    assert "Choose structure from the information" in provider.prompt
    assert "not from whether the user requests a format" in provider.prompt
    assert "multiple distinct observations, findings, features, or items" in provider.prompt
    assert "Use numbered lists only for sequential steps or ordered procedures" in provider.prompt
    assert "group by image or analytical category" in provider.prompt
    assert "For numerical answers, use no numbered-list prefixes" in provider.prompt
    assert "inside bold markers (for example **17.4%**)" in provider.prompt
    assert "value is optional" in provider.prompt
    assert '"value":"17.4%"' in provider.prompt
    assert "Examples are formats only; never copy their claims" in provider.prompt
    assert "Never omit a requested answer-critical fact" in provider.prompt
    assert "Do not add per-image descriptions" in provider.prompt
    schema = provider.schema
    assert schema["properties"]["findings"]["maxItems"] == 8
    assert schema["properties"]["conflicts"]["maxItems"] == 2
    assert schema["properties"]["unresolved"]["maxItems"] == 4
    assert schema["$defs"]["JointVisionFinding"]["properties"]["statement"]["maxLength"] == 180
    finding_schema = schema["$defs"]["JointVisionFinding"]
    assert "value" not in finding_schema["required"]
    value_schema = finding_schema["properties"]["value"]
    assert value_schema["anyOf"] == [
        {"maxLength": 120, "type": "string"},
        {"type": "null"},
    ]
    assert "Null is valid for qualitative findings" in value_schema["description"]


def test_targeted_joint_question_rejects_findings_over_its_strict_output_limit() -> None:
    class ExcessiveFindingsProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            return json.dumps({
                "final_answer": "Answer.",
                "findings": [
                    {
                        "finding_id": f"finding-{index}",
                        "statement": f"Finding {index}.",
                        "value": str(index),
                        "answer_critical": False,
                        "evidence_status": "directly_readable",
                        "image_indices": [1],
                    }
                    for index in range(1, 10)
                ],
                "conflicts": [],
                "unresolved": [],
            }), "qwen3-vl:2b-instruct-q4_K_M"

    tasks = [
        VisionTask(
            task_id=f"bounded-{index}",
            task_kind=VisionTaskKind.VISUAL_QUESTION,
            question="What values are shown?",
            source_ref=source_reference(f"bounded-image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    with pytest.raises(ProviderError) as error:
        asyncio.run(analyze_images_together(
            tasks,
            normalized_pngs=[b"one", b"two"],
            dimensions=[(20, 20), (20, 20)],
            provider=ExcessiveFindingsProvider(),
        ))
    assert error.value.code == "vision_output_invalid"


def test_joint_vision_rejects_json_completed_at_ollama_length_limit() -> None:
    class LengthLimitedProvider:
        last_metrics = InferenceMetrics(
            wall_seconds=1,
            done=True,
            done_reason="length",
            prompt_tokens=5279,
            generated_tokens=2913,
        )

        async def generate_vision(self, prompt, response_schema, image_bytes):
            return json.dumps({
                "final_answer": "The requested values are unclear.",
                "findings": [],
                "conflicts": [],
                "unresolved": [],
            }), "qwen3-vl:2b-instruct-q4_K_M"

    tasks = [
        VisionTask(
            task_id=f"length-{index}",
            task_kind=VisionTaskKind.VISUAL_QUESTION,
            question="Identify the requested values.",
            source_ref=source_reference(f"length-image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    with pytest.raises(ProviderError, match="reached its generation limit") as error:
        asyncio.run(analyze_images_together(
            tasks,
            normalized_pngs=[b"one", b"two"],
            dimensions=[(20, 20), (20, 20)],
            provider=LengthLimitedProvider(),
        ))
    assert error.value.code == "vision_output_invalid"


def test_joint_vision_deduplicates_repeated_findings_and_description_sentences() -> None:
    final_answer = (
        "The chart peaks in March and bottoms in July (Image 1); "
        "the valve label is V-2 (Image 2)."
    )

    class RepeatedFindingsProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            repeated = [
                {
                    "finding_id": f"finding-{index}",
                    "statement": (
                        "The chart peaks in March. The chart peaks in March."
                        if index % 2
                        else "The chart peaks in March! The chart peaks in March!"
                    ),
                    "value": "March",
                    "answer_critical": True,
                    "evidence_status": "directly_readable",
                    "image_indices": [1],
                }
                for index in range(1, 13)
            ]
            repeated.extend([
                {
                    "finding_id": "finding-13",
                    "statement": "The chart minimum is in July.",
                    "value": "July",
                    "answer_critical": True,
                    "evidence_status": "directly_readable",
                    "image_indices": [1],
                },
                {
                    "finding_id": "finding-14",
                    "statement": "The valve label is V-2.",
                    "value": "V-2",
                    "answer_critical": True,
                    "evidence_status": "directly_readable",
                    "image_indices": [2],
                },
            ])
            return (json.dumps({
                "final_answer": final_answer,
                "findings": repeated,
                "conflicts": [],
                "unresolved": [],
            }), "qwen3-vl:2b-instruct-q4_K_M")

    tasks = [
        VisionTask(
            task_id=f"repeat-{index}",
            task_kind=VisionTaskKind.CHART_INTERPRETATION,
            question="What are the chart peak and minimum, and the valve label?",
            source_ref=source_reference(f"repeat-image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    draft, results, _ = asyncio.run(analyze_images_together(
        tasks,
        normalized_pngs=[b"one", b"two"],
        dimensions=[(20, 20), (20, 20)],
        provider=RepeatedFindingsProvider(),
    ))

    assert draft.final_answer == final_answer
    assert len(draft.findings) == 3
    assert [finding.image_indices for finding in draft.findings] == [[1], [1], [2]]
    assert results[0].description == "The chart peaks in March.; The chart minimum is in July."
    assert results[0].description.count("The chart peaks in March") == 1
    assert results[1].description == "The valve label is V-2."
    assert len(results[0].observations) == 2
    assert len(results[1].observations) == 1


def test_joint_vision_discards_irrelevant_absence_and_invalid_supplementary_entries() -> None:
    class IrrelevantAbsenceProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            return (json.dumps({
                "final_answer": "The chart records 42 units (Image 1); the valve is blue (Image 2).",
                "findings": [
                    {
                        "finding_id": "finding-1",
                        "statement": "The chart records 42 units.",
                        "value": "42 units",
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": [1],
                    },
                    {
                        "finding_id": "finding-2",
                        "statement": "The valve is blue.",
                        "value": "blue",
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": [2],
                    },
                ],
                "conflicts": [
                    {"finding_ids": ["finding-1", "finding-2"]},
                ],
                "unresolved": [
                    {
                        "description": "42 units are absent from Image 2.",
                        "image_indices": [2],
                    },
                    {
                        "description": "A requested detail is absent from an unknown image.",
                        "image_indices": [3],
                    },
                ],
            }), "qwen3-vl:2b-instruct-q4_K_M")

    tasks = [
        VisionTask(
            task_id=f"independent-{index}",
            task_kind=VisionTaskKind.VISUAL_QUESTION,
            question="What value is on the chart and what color is the valve?",
            source_ref=source_reference(f"independent-image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    draft, _, _ = asyncio.run(analyze_images_together(
        tasks,
        normalized_pngs=[b"one", b"two"],
        dimensions=[(20, 20), (20, 20)],
        provider=IrrelevantAbsenceProvider(),
    ))

    assert draft.final_answer.startswith("The chart records 42 units")
    assert len(draft.findings) == 2
    assert draft.conflicts == []
    assert draft.unresolved == []


@pytest.mark.parametrize(
    ("first_images", "second_images", "first_value", "second_value", "expected_conflicts"),
    [
        ([1], [2], "42 hours", "37 hours", 1),
        ([1], [2], "42 hours", "42 hours", 0),
        ([1], [1], "42 hours", "37 hours", 0),
    ],
)
def test_joint_vision_conflicts_need_distinct_image_support(
    first_images: list[int],
    second_images: list[int],
    first_value: str,
    second_value: str,
    expected_conflicts: int,
) -> None:
    class ConflictProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            return (json.dumps({
                "final_answer": "The first image shows 42 hours and the second shows 37 hours.",
                "findings": [
                    {
                        "finding_id": "finding-1",
                        "statement": "The reported downtime is 42 hours.",
                        "value": first_value,
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": first_images,
                    },
                    {
                        "finding_id": "finding-2",
                        "statement": "The reported downtime is 37 hours.",
                        "value": second_value,
                        "answer_critical": True,
                        "evidence_status": "directly_readable",
                        "image_indices": second_images,
                    },
                ],
                "conflicts": [{
                    "finding_ids": ["finding-1", "finding-2"],
                    "description": "The images report different downtime values.",
                }],
                "unresolved": [],
            }), "qwen3-vl:2b-instruct-q4_K_M")

    tasks = [
        VisionTask(
            task_id=f"conflict-{index}",
            task_kind=VisionTaskKind.CHART_INTERPRETATION,
            question="Compare reported downtime",
            source_ref=source_reference(f"image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    draft, _, _ = asyncio.run(analyze_images_together(
        tasks,
        normalized_pngs=[b"one", b"two"],
        dimensions=[(20, 20), (20, 20)],
        provider=ConflictProvider(),
    ))
    assert len(draft.findings) == 2
    assert draft.final_answer.startswith("The first image shows")
    assert len(draft.conflicts) == expected_conflicts
    if expected_conflicts == 0:
        assert draft.conflicts == []


@pytest.mark.parametrize("answer_critical", [True, False])
def test_joint_vision_handles_values_omitted_from_final_answer(
    answer_critical: bool,
) -> None:
    original_answer = "The diagram shows a return flow to the reservoir."

    class AnswerProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            return (json.dumps({
                "final_answer": original_answer,
                "findings": [{
                    "finding_id": "finding-1",
                    "statement": "The label on the reservoir reads Tank 7.",
                    "value": "Tank 7",
                    "answer_critical": answer_critical,
                    "evidence_status": "directly_readable",
                    "image_indices": [1],
                }],
                "conflicts": [],
                "unresolved": [],
            }), "qwen3-vl:2b-instruct-q4_K_M")

    tasks = [
        VisionTask(
            task_id=f"answer-{index}",
            task_kind=VisionTaskKind.DIAGRAM_INTERPRETATION,
            question="What flow does the diagram show?",
            source_ref=source_reference(f"answer-image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    draft, _, _ = asyncio.run(analyze_images_together(
        tasks,
        normalized_pngs=[b"one", b"two"],
        dimensions=[(20, 20), (20, 20)],
        provider=AnswerProvider(),
    ))
    assert draft.findings[0].value == "Tank 7"
    assert draft.findings[0].answer_critical is answer_critical
    if answer_critical:
        assert draft.final_answer.startswith(original_answer)
        assert "Key findings:" in draft.final_answer
        assert f"- Tank 7 (sources: {tasks[0].source_ref})" in draft.final_answer
    else:
        assert draft.final_answer == original_answer


@pytest.mark.parametrize("evidence_status", ["directly_readable", "visual_estimate"])
@pytest.mark.parametrize("value_mode", ["omitted", "null"])
def test_joint_vision_accepts_qualitative_readable_findings_without_value(
    evidence_status: str, value_mode: str
) -> None:
    class QualitativeProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            finding = {
                "finding_id": "finding-1",
                "statement": "Cell C3 has the highest defect rate.",
                "answer_critical": True,
                "evidence_status": evidence_status,
                "image_indices": [1],
            }
            if value_mode == "null":
                finding["value"] = None
            return (json.dumps({
                "final_answer": "Cell C3 has the highest defect rate (Image 1).",
                "findings": [finding],
                "conflicts": [],
                "unresolved": [],
            }), "qwen3-vl:2b-instruct-q4_K_M")

    tasks = [
        VisionTask(
            task_id=f"qualitative-{index}",
            task_kind=VisionTaskKind.VISUAL_QUESTION,
            question="Which cell has the highest defect rate?",
            source_ref=source_reference(f"qualitative-image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    draft, _, _ = asyncio.run(analyze_images_together(
        tasks,
        normalized_pngs=[b"one", b"two"],
        dimensions=[(20, 20), (20, 20)],
        provider=QualitativeProvider(),
    ))
    assert draft.findings[0].statement == "Cell C3 has the highest defect rate."
    assert draft.findings[0].value is None
    assert draft.findings[0].answer_critical is True
    assert draft.findings[0].image_indices == [1]


@pytest.mark.parametrize(
    ("final_answer", "finding_statement", "expected_reason"),
    [
        (
            "The largest share is shown on the chart.",
            "The largest share is from cause A.",
            "numeric visual answer is missing",
        ),
        (
            "The combined share is 55% (Image 1).",
            "The two causes are largest.",
            "numeric answer is unsupported by critical findings",
        ),
    ],
)
def test_joint_vision_numeric_question_requires_numeric_critical_evidence(
    final_answer: str, finding_statement: str, expected_reason: str
) -> None:
    class NumericAnswerProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            return (json.dumps({
                "final_answer": final_answer,
                "findings": [{
                    "finding_id": "finding-1",
                    "statement": finding_statement,
                    "value": None,
                    "answer_critical": True,
                    "evidence_status": "directly_readable",
                    "image_indices": [1],
                }],
                "conflicts": [],
                "unresolved": [],
            }), "qwen3-vl:2b-instruct-q4_K_M")

    tasks = [
        VisionTask(
            task_id=f"numeric-{index}",
            task_kind=VisionTaskKind.VISUAL_QUESTION,
            question="Calculate the combined share of the top two causes.",
            source_ref=source_reference(f"numeric-image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    with pytest.raises(ProviderError) as error:
        asyncio.run(analyze_images_together(
            tasks,
            normalized_pngs=[b"one", b"two"],
            dimensions=[(20, 20), (20, 20)],
            provider=NumericAnswerProvider(),
        ))
    assert error.value.code == "vision_output_invalid"
    assert expected_reason in str(error.value.__cause__)


def test_joint_vision_allows_numerical_question_when_critical_measurement_is_unavailable() -> None:
    class UnavailableNumericProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            return (json.dumps({
                "final_answer": "The combined share cannot be established from these images.",
                "findings": [{
                    "finding_id": "finding-1",
                    "statement": "The downtime percentages are not shown.",
                    "value": None,
                    "answer_critical": True,
                    "evidence_status": "unavailable",
                    "image_indices": [2],
                }],
                "conflicts": [],
                "unresolved": [{
                    "description": "The downtime percentages are not shown.",
                    "image_indices": [2],
                }],
            }), "qwen3-vl:2b-instruct-q4_K_M")

    tasks = [
        VisionTask(
            task_id=f"unavailable-numeric-{index}",
            task_kind=VisionTaskKind.VISUAL_QUESTION,
            question="Calculate the combined share of the top two causes.",
            source_ref=source_reference(f"unavailable-numeric-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    draft, _, _ = asyncio.run(analyze_images_together(
        tasks,
        normalized_pngs=[b"one", b"two"],
        dimensions=[(20, 20), (20, 20)],
        provider=UnavailableNumericProvider(),
    ))

    assert draft.findings[0].evidence_status == "unavailable"
    assert draft.findings[0].value is None
    assert draft.unresolved[0].image_indices == [2]


@pytest.mark.parametrize(
    ("statement", "value", "reason"),
    [
        ("   ", None, "finding statement is not meaningful"),
        ("x", None, "finding statement is not meaningful"),
        ("A qualitative claim.", "  ", "finding value is empty"),
    ],
)
def test_joint_vision_rejects_blank_finding_text(
    statement: str, value: str | None, reason: str
) -> None:
    class BlankFindingProvider:
        async def generate_vision(self, prompt, response_schema, image_bytes):
            return (json.dumps({
                "final_answer": "A qualitative claim is visible.",
                "findings": [{
                    "finding_id": "finding-1",
                    "statement": statement,
                    "value": value,
                    "answer_critical": True,
                    "evidence_status": "directly_readable",
                    "image_indices": [1],
                }],
                "conflicts": [],
                "unresolved": [],
            }), "qwen3-vl:2b-instruct-q4_K_M")

    tasks = [
        VisionTask(
            task_id=f"blank-{index}",
            task_kind=VisionTaskKind.VISUAL_QUESTION,
            question="Which cell is highlighted?",
            source_ref=source_reference(f"blank-image-{index}".encode()),
            image_index=index,
            image_count=2,
        )
        for index in (1, 2)
    ]
    with pytest.raises(ProviderError) as error:
        asyncio.run(analyze_images_together(
            tasks,
            normalized_pngs=[b"one", b"two"],
            dimensions=[(20, 20), (20, 20)],
            provider=BlankFindingProvider(),
        ))

    assert error.value.code == "vision_output_invalid"
    assert str(error.value.__cause__) == reason


def test_sandboxed_image_validator_normalizes_image_without_running_ocr() -> None:
    from core.document_ai.image_validation import SandboxedImageValidator

    source = pymupdf.open()
    page = source.new_page(width=96, height=64)
    page.draw_rect(pymupdf.Rect(10, 10, 80, 45), color=(0, 0, 0), fill=(0.4, 0.7, 0.5))
    image = page.get_pixmap(alpha=False).tobytes("png")
    source.close()
    validated = asyncio.run(SandboxedImageValidator().validate(image))
    assert validated.media_type == "image/png"
    assert (validated.width, validated.height) == (96, 64)
    assert validated.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
