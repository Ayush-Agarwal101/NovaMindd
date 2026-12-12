from __future__ import annotations

import asyncio
import json

import pytest

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from core.inference import routing as routing_module
from core.inference.provider import OllamaProvider, ProviderError
from core.inference.resources import ResourceBudget
from core.inference.routing import (
    EMBEDDING_CAPABILITY,
    EMBEDDING_MODEL_ID,
    VISION_MODEL_ID,
    LatencyTier,
    ModelManifest,
    ModelRegistry,
    ModelRouter,
    OllamaResidency,
    RuntimeSnapshot,
    TaskAnalysis,
    TaskCategory,
    analyze_task,
    inference_trace_scope,
    select_model,
)
from tests.helpers import TEST_TOKEN, InProcessPDFParser, SyncASGITestClient, make_pdf


def test_task_analysis_classifies_multiple_capabilities_without_model_call() -> None:
    analysis = analyze_task("Analyze this document diagram and explain the page citations")
    assert analysis.categories == {
        TaskCategory.DOCUMENT,
        TaskCategory.VISION,
        TaskCategory.REASONING,
    }
    assert analysis.required_capabilities == {
        "document_processing",
        "vision",
        "reasoning",
    }


def test_capability_matching_requires_every_capability() -> None:
    registry = ModelRegistry(
        (
            ModelManifest("text", frozenset({"document_processing"}), 1000, LatencyTier.STANDARD),
            ModelManifest(
                "multi",
                frozenset({"document_processing", "reasoning"}),
                1000,
                LatencyTier.STANDARD,
            ),
        )
    )
    analysis = TaskAnalysis(
        frozenset({TaskCategory.DOCUMENT, TaskCategory.REASONING}),
        frozenset({"document_processing", "reasoning"}),
    )
    selected = select_model(
        analysis,
        registry,
        RuntimeSnapshot(frozenset({"text", "multi"}), {}, 2000),
    )
    assert selected.model_id == "multi"


def test_embedding_model_is_registered_as_embedding_not_generation() -> None:
    registry = ModelRegistry()
    embedding = next(item for item in registry.entries() if item.model_id == EMBEDDING_MODEL_ID)

    assert embedding.capabilities == frozenset({EMBEDDING_CAPABILITY})
    with pytest.raises(ProviderError, match="No installed local model"):
        select_model(
            analyze_task("Summarize this document"),
            registry,
            RuntimeSnapshot(frozenset({EMBEDDING_MODEL_ID}), {}, 6141),
        )


def test_registry_rejects_duplicate_and_malformed_manifests() -> None:
    manifest = ModelManifest("one", frozenset({"reasoning"}), 1000, LatencyTier.STANDARD)
    with pytest.raises(ValueError, match="unique"):
        ModelRegistry((manifest, manifest))
    with pytest.raises(ValueError, match="identifier"):
        ModelManifest("bad\nmodel", frozenset({"reasoning"}), 1000, LatencyTier.STANDARD)


@pytest.mark.parametrize(
    "runtime",
    [
        RuntimeSnapshot(frozenset(), {}, 6000),
        RuntimeSnapshot(frozenset({"qwen2.5:3b"}), {}, 1000),
        RuntimeSnapshot(frozenset({"qwen2.5:3b"}), {}, 6000, frozenset()),
    ],
)
def test_constraint_filtering_rejects_unavailable_vram_or_policy(runtime: RuntimeSnapshot) -> None:
    analysis = analyze_task("Summarize the document")
    with pytest.raises(ProviderError, match="No installed local model"):
        select_model(analysis, ModelRegistry(), runtime)


def test_latency_tier_filters_slow_candidate_and_vision_has_no_qwen_match() -> None:
    batch_registry = ModelRegistry(
        (ModelManifest("batch", frozenset({"reasoning"}), 1000, LatencyTier.BATCH),)
    )
    with pytest.raises(ProviderError):
        select_model(
            analyze_task("Quickly explain the finding"),
            batch_registry,
            RuntimeSnapshot(frozenset({"batch"}), {}, 2000),
        )
    with pytest.raises(ProviderError):
        select_model(
            analyze_task("Describe this image"),
            ModelRegistry(),
            RuntimeSnapshot(frozenset({"qwen2.5:3b"}), {}, 6000),
        )


def test_selection_prefers_resident_model_then_qwen_fallback_priority() -> None:
    registry = ModelRegistry(
        (
            ModelManifest(
                "other", frozenset({"reasoning"}), 1000, LatencyTier.STANDARD, fallback_priority=5
            ),
            ModelManifest(
                "qwen2.5:3b",
                frozenset({"reasoning"}),
                2400,
                LatencyTier.STANDARD,
                fallback_priority=0,
            ),
        )
    )
    analysis = analyze_task("Explain this")
    assert (
        select_model(
            analysis,
            registry,
            RuntimeSnapshot(frozenset({"other", "qwen2.5:3b"}), {"other": 900}, 6000),
        ).model_id
        == "other"
    )
    assert (
        select_model(
            analysis,
            registry,
            RuntimeSnapshot(frozenset({"other", "qwen2.5:3b"}), {}, 6000),
        ).model_id
        == "qwen2.5:3b"
    )


class ManagedProvider:
    model = "qwen2.5:3b"

    def __init__(self, installed: set[str], resident: dict[str, int]) -> None:
        self.installed = installed
        self.resident = resident
        self.generated_model: str | None = None

    async def list_installed_models(self) -> set[str]:
        return self.installed

    async def list_resident_models(self) -> dict[str, int]:
        return self.resident

    async def generate_for_model(
        self, model: str, prompt: str, response_schema: dict[str, object]
    ) -> str:
        self.generated_model = model
        return "ok"

    async def generate_vision_for_model(
        self, model: str, prompt: str, response_schema: dict[str, object], image_bytes: bytes
    ) -> str:
        self.generated_model = model
        return "vision-ok"


def test_router_uses_only_installed_registered_local_fallback() -> None:
    unavailable = ModelRouter(ManagedProvider(set(), {}))
    with pytest.raises(ProviderError) as error:
        asyncio.run(unavailable.generate("Explain this document", {"type": "object"}))
    assert error.value.code == "no_eligible_model"

    provider = ManagedProvider({"qwen2.5:3b"}, {})
    router = ModelRouter(provider)
    assert asyncio.run(router.generate("Explain this document", {"type": "object"})) == "ok"
    assert provider.generated_model == "qwen2.5:3b"


def test_router_trace_records_selection_inference_time_and_runtime_snapshots() -> None:
    class ResidencyTransitionProvider(ManagedProvider):
        def __init__(self) -> None:
            super().__init__({"qwen2.5-coder:7b"}, {})
            self.residency_snapshots = [{}, {"qwen2.5-coder:7b": 2200}]

        async def list_resident_models(self) -> dict[str, int]:
            return self.residency_snapshots.pop(0)

    provider = ResidencyTransitionProvider()
    router = ModelRouter(provider, default_model_ids={"coding": "qwen2.5-coder:7b"})
    with inference_trace_scope("coding", "coding-request-1") as trace:
        output, model_id = asyncio.run(
            router.generate_coding("write a script", {"type": "object"})
        )

    event = trace.events[0]
    assert (output, model_id) == ("ok", "qwen2.5-coder:7b")
    assert event.selected_by_router is True
    assert event.model_id == "qwen2.5-coder:7b"
    assert event.used_for_inference is True
    assert event.resident_before is False
    assert event.resident_after is True
    assert event.residency_checked_before_at is not None
    assert event.residency_checked_after_at is not None
    assert event.inference_started_at is not None
    assert event.completed_at >= event.inference_started_at
    assert event.duration_ms is not None
    assert event.status == "completed"


def test_router_trace_marks_unselected_and_failed_inference_accurately() -> None:
    missing = ModelRouter(ManagedProvider(set(), {}))
    with inference_trace_scope("document", "unselected-request") as unselected_trace:
        with pytest.raises(ProviderError):
            asyncio.run(missing.generate_document("question", {"type": "object"}))
    rejected = unselected_trace.events[0]
    assert rejected.selected_by_router is False
    assert rejected.model_id is None
    assert rejected.used_for_inference is False
    assert rejected.inference_started_at is None
    assert rejected.status == "failed"

    class FailingProvider(ManagedProvider):
        async def generate_for_model(self, model, prompt, response_schema):
            raise ProviderError("inference_timeout", "private timeout details")

    failing = ModelRouter(
        FailingProvider({"qwen2.5:3b"}, {"qwen2.5:3b": 2100}),
        default_model_ids={"document": "qwen2.5:3b"},
    )
    with inference_trace_scope("document", "failed-request") as failed_trace:
        with pytest.raises(ProviderError):
            asyncio.run(failing.generate_document("question", {"type": "object"}))
    failed = failed_trace.events[0]
    assert failed.selected_by_router is True
    assert failed.used_for_inference is False
    assert failed.resident_before is True
    assert failed.resident_after is True
    assert failed.status == "failed"
    assert failed.error_code == "inference_timeout"


def test_trace_reports_nonresident_postcheck_without_claiming_an_unload() -> None:
    class PostInferenceNonresidentProvider(ManagedProvider):
        def __init__(self) -> None:
            super().__init__({"qwen2.5:3b"}, {"qwen2.5:3b": 2100})
            self.snapshots = [{"qwen2.5:3b": 2100}, {}]

        async def list_resident_models(self) -> dict[str, int]:
            return self.snapshots.pop(0)

    router = ModelRouter(
        PostInferenceNonresidentProvider(),
        default_model_ids={"document": "qwen2.5:3b"},
    )
    with inference_trace_scope("document", "resident-transition") as trace:
        asyncio.run(router.generate_document("question", {"type": "object"}))

    event = trace.events[0]
    assert event.resident_before is True
    assert event.resident_after is False
    assert event.status == "completed"
    assert not hasattr(event, "unloaded")


def test_document_route_uses_explicit_capability_not_prompt_words() -> None:
    provider = ManagedProvider({"qwen2.5:3b", VISION_MODEL_ID}, {})
    router = ModelRouter(
        provider,
        default_model_ids={"document": "qwen2.5:3b"},
    )

    output = asyncio.run(
        router.generate_document(
            "Summarize visual inspection results and explain the function of each component.",
            {"type": "object"},
        )
    )

    assert output == "ok"
    assert provider.generated_model == "qwen2.5:3b"


@pytest.mark.parametrize(
    ("analysis", "runtime", "expected_reason"),
    [
        (
            TaskAnalysis(
                frozenset({TaskCategory.VISION}),
                frozenset({TaskCategory.VISION.value}),
            ),
            RuntimeSnapshot(frozenset({"qwen2.5:3b"}), {}, 6141),
            "capability_mismatch",
        ),
        (
            TaskAnalysis(
                frozenset({TaskCategory.DOCUMENT}),
                frozenset({TaskCategory.DOCUMENT.value}),
            ),
            RuntimeSnapshot(frozenset({"qwen2.5:3b"}), {"other": 5000}, 6141),
            "resource_limit",
        ),
        (
            TaskAnalysis(
                frozenset({TaskCategory.DOCUMENT}),
                frozenset({TaskCategory.DOCUMENT.value}),
            ),
            RuntimeSnapshot(frozenset(), {}, 6141),
            "not_installed",
        ),
    ],
)
def test_no_eligible_model_error_reports_bounded_rejection_reason(
    analysis: TaskAnalysis, runtime: RuntimeSnapshot, expected_reason: str
) -> None:
    with pytest.raises(ProviderError) as error:
        select_model(analysis, ModelRegistry(), runtime)

    assert error.value.code == "no_eligible_model"
    assert error.value.diagnostics is not None
    assert error.value.diagnostics[expected_reason] >= 1
    assert all(0 < count <= 999 for count in error.value.diagnostics.values())


def test_document_api_exposes_resource_rejection_diagnostics(tmp_path) -> None:
    class OverBudgetProvider(ManagedProvider):
        def __init__(self) -> None:
            super().__init__({"qwen2.5:3b"}, {"other-model": 5000})

    router = ModelRouter(
        OverBudgetProvider(),
        vram_budget_mib=6141,
        default_model_ids={"document": "qwen2.5:3b"},
    )
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        router,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "inspection.pdf",
                    make_pdf(["Pump inspection is required monthly."]),
                    "application/pdf",
                )
            },
        )
        response = client.post(
            f"/api/documents/{uploaded.json()['document_id']}/questions",
            json={"question": "How often is pump inspection required?"},
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "no_eligible_model"
    assert response.json()["error"]["diagnostics"]["resource_limit"] >= 1
    trace = response.json()["error"]["inference_trace"]
    assert len(trace) == 2
    assert all(item["selected_by_router"] is False for item in trace)
    assert all(item["used_for_inference"] is False for item in trace)


def test_document_api_returns_and_audits_actual_inference_trace(tmp_path) -> None:
    router = ModelRouter(
        ManagedProvider({"qwen2.5:3b"}, {}),
        default_model_ids={"document": "qwen2.5:3b"},
    )
    settings = Settings(data_dir=tmp_path / "trace-data")
    app = create_app(
        settings,
        router,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "inspection.pdf",
                    make_pdf(["The pump is inspected monthly."]),
                    "application/pdf",
                )
            },
        )
        response = client.post(
            f"/api/documents/{uploaded.json()['document_id']}/questions",
            json={"question": "How often is the pump inspected?"},
        )

    assert response.status_code == 200
    trace = response.json()["model_trace"]
    assert len(trace) == 2
    assert all(item["pipeline"] == "document" for item in trace)
    assert all(item["model_id"] == "qwen2.5:3b" for item in trace)
    assert all(item["used_for_inference"] is True for item in trace)
    events = [
        json.loads(line)
        for line in (settings.data_dir / "audit" / "events.jsonl").read_text().splitlines()
    ]
    inference = next(event for event in events if event["action"] == "inference.document")
    assert inference["model_id"] == "qwen2.5:3b"
    assert inference["inference_started_at"]
    assert sum(event["action"] == "inference.document" for event in events) == 2
    assert inference["inference_completed_at"]
    assert inference["model_used"] is True


def test_vision_router_requires_installed_compatible_model_and_respects_residency() -> None:
    text_only_provider = ManagedProvider({"qwen2.5:3b"}, {})
    with pytest.raises(ProviderError) as unavailable:
        asyncio.run(
            ModelRouter(text_only_provider).generate_vision(
                "Describe this image", {"type": "object"}, b"normalized-png"
            )
        )
    assert unavailable.value.code == "no_eligible_model"

    vision_provider = ManagedProvider({"qwen2.5:3b", VISION_MODEL_ID}, {})
    router = ModelRouter(
        vision_provider,
        default_model_ids={"vision": VISION_MODEL_ID},
    )
    # Unified Workflow holds an outer trace scope for the full run. It must not
    # change the capability/label of a nested Vision call.
    with inference_trace_scope("reasoning", "vision-request") as vision_trace:
        response, selected = asyncio.run(
            router.generate_vision("Interpret this chart", {"type": "object"}, b"normalized-png")
        )
    assert (response, selected) == ("vision-ok", VISION_MODEL_ID)
    assert vision_trace.events[0].model_id == VISION_MODEL_ID
    assert vision_trace.events[0].pipeline == "vision"
    assert vision_trace.events[0].used_for_inference is True

    reasoning_router = ModelRouter(
        ManagedProvider({"qwen2.5:3b"}, {}),
        default_model_ids={"reasoning": "qwen2.5:3b"},
    )
    with inference_trace_scope("reasoning", "reasoning-request") as reasoning_trace:
        _, reasoning_model = asyncio.run(
            reasoning_router.generate_reasoning("synthesize this", {"type": "object"})
        )
    assert reasoning_model == "qwen2.5:3b"
    assert reasoning_trace.events[0].pipeline == "reasoning"
    assert reasoning_trace.events[0].used_for_inference is True

    resident_text_provider = ManagedProvider({"qwen2.5:3b", VISION_MODEL_ID}, {"qwen2.5:3b": 2200})
    with pytest.raises(ProviderError) as over_budget:
        asyncio.run(
            ModelRouter(resident_text_provider, vram_budget_mib=6141).generate_vision(
                "Describe this image", {"type": "object"}, b"normalized-png"
            )
        )
    assert over_budget.value.code == "no_eligible_model"


def test_vision_inference_uses_fresh_resource_budget_and_allows_safe_partial_offload() -> None:
    class PartialOffloadProvider(ManagedProvider):
        async def generate_vision_for_model(self, model, prompt, response_schema, image_bytes):
            self.generated_model = model
            return "vision-ok"

    observed = 0

    async def resources() -> ResourceBudget:
        nonlocal observed
        observed += 1
        return ResourceBudget(
            mode="automatic",
            reserve_mib=1024,
            configured_budget_mib=None,
            effective_budget_mib=5120,
            available_vram_mib=768,
            gpu_name="NVIDIA RTX 4050 Laptop GPU",
            gpu_total_mib=6144,
            gpu_free_mib=768,
            gpu_status="available",
            ram_total_mib=16384,
            ram_available_mib=10000,
            ram_status="available",
        )

    provider = PartialOffloadProvider({VISION_MODEL_ID}, {})
    router = ModelRouter(provider, resource_budget_provider=resources)
    output, model_id = asyncio.run(
        router.generate_vision("Interpret this image", {"type": "object"}, b"image")
    )

    assert (output, model_id) == ("vision-ok", VISION_MODEL_ID)
    assert observed == 1
    assert provider.generated_model == VISION_MODEL_ID


def test_router_passes_resource_selected_context_to_joint_ollama_vision() -> None:
    class ContextCaptureOllama(OllamaProvider):
        def __init__(self) -> None:
            super().__init__("http://127.0.0.1:11434", VISION_MODEL_ID)
            self.num_ctx: int | None = None

        async def list_installed_models(self) -> set[str]:
            return {VISION_MODEL_ID}

        async def list_resident_models(self) -> dict[str, int]:
            return {}

        async def list_runtime_models(self) -> dict[str, int | None]:
            return {}

        async def generate_vision_for_model(
            self, model, prompt, response_schema, image_bytes, *, num_ctx=None
        ) -> str:
            self.num_ctx = num_ctx
            return "vision-ok"

    async def resources() -> ResourceBudget:
        return ResourceBudget(
            mode="automatic",
            reserve_mib=1024,
            configured_budget_mib=None,
            effective_budget_mib=6144,
            available_vram_mib=6144,
            gpu_name="NVIDIA test GPU",
            gpu_total_mib=7168,
            gpu_free_mib=6144,
            gpu_status="available",
            ram_total_mib=32768,
            ram_available_mib=16000,
            ram_status="available",
        )

    provider = ContextCaptureOllama()
    router = ModelRouter(provider, resource_budget_provider=resources)
    output, model_id = asyncio.run(
        router.generate_vision("Compare two images", {"type": "object"}, (b"one", b"two"))
    )

    assert (output, model_id) == ("vision-ok", VISION_MODEL_ID)
    assert provider.num_ctx == 16384


def test_router_reclaims_idle_residency_then_loads_the_eligible_model() -> None:
    class ReclaimableProvider(ManagedProvider):
        def __init__(self) -> None:
            super().__init__({"qwen2.5:3b", VISION_MODEL_ID}, {"qwen2.5:3b": 2200})
            self.unloaded: list[str] = []
            self.loaded: list[str] = []
            self.calls: list[str] = []

        async def unload_model(self, model: str) -> None:
            self.calls.append(f"unload:{model}")
            self.unloaded.append(model)
            self.resident.pop(model, None)

        async def load_model(self, model: str) -> None:
            self.calls.append(f"load:{model}")
            self.loaded.append(model)
            self.resident[model] = 4096

        async def generate_vision_for_model(
            self, model, prompt, response_schema, image_bytes
        ) -> str:
            self.calls.append(f"infer:{model}")
            self.generated_model = model
            return "vision-ok"

    provider = ReclaimableProvider()
    router = ModelRouter(
        provider,
        vram_budget_mib=6141,
        default_model_ids={"vision": VISION_MODEL_ID},
    )
    result = asyncio.run(
        router.generate_vision("Interpret this chart", {"type": "object"}, b"image")
    )
    assert result == ("vision-ok", VISION_MODEL_ID)
    assert provider.unloaded == ["qwen2.5:3b"]
    assert provider.loaded == [VISION_MODEL_ID]
    assert provider.calls == [
        "unload:qwen2.5:3b",
        f"load:{VISION_MODEL_ID}",
        f"infer:{VISION_MODEL_ID}",
    ]


def test_router_never_reclaims_a_model_with_an_active_inference() -> None:
    class ReclaimableProvider(ManagedProvider):
        def __init__(self) -> None:
            super().__init__({"qwen2.5:3b", VISION_MODEL_ID}, {"qwen2.5:3b": 2200})
            self.unloaded: list[str] = []
            self.loaded: list[str] = []
            self.vision_calls = 0

        async def unload_model(self, model: str) -> None:
            self.unloaded.append(model)
            self.resident.pop(model, None)

        async def load_model(self, model: str) -> None:
            self.loaded.append(model)

        async def generate_vision_for_model(
            self, model, prompt, response_schema, image_bytes
        ) -> str:
            self.vision_calls += 1
            return "unexpected"

    provider = ReclaimableProvider()
    router = ModelRouter(
        provider, vram_budget_mib=6141, default_model_ids={"vision": VISION_MODEL_ID}
    )
    routing_module._begin_runtime_inference(
        "active-document-call", "document", "document-request", "qwen2.5:3b"
    )
    try:
        with pytest.raises(ProviderError) as error:
            asyncio.run(
                router.generate_vision("Interpret this chart", {"type": "object"}, b"image")
            )
    finally:
        routing_module._finish_runtime_inference("active-document-call")
    assert error.value.code == "no_eligible_model"
    assert provider.unloaded == []
    assert provider.loaded == []
    assert provider.vision_calls == 0


def test_router_retains_no_eligible_failure_when_idle_unloads_do_not_free_enough() -> None:
    class ReclaimableProvider(ManagedProvider):
        def __init__(self) -> None:
            super().__init__({"qwen2.5:3b", VISION_MODEL_ID}, {"qwen2.5:3b": 1200})
            self.unloaded: list[str] = []
            self.loaded: list[str] = []

        async def unload_model(self, model: str) -> None:
            self.unloaded.append(model)
            self.resident.pop(model, None)

        async def load_model(self, model: str) -> None:
            self.loaded.append(model)

    provider = ReclaimableProvider()
    router = ModelRouter(
        provider,
        vram_budget_mib=3500,
        default_model_ids={"vision": VISION_MODEL_ID},
    )
    with pytest.raises(ProviderError) as error:
        asyncio.run(
            router.generate_vision("Interpret this chart", {"type": "object"}, b"image")
        )
    assert error.value.code == "no_eligible_model"
    assert provider.unloaded == ["qwen2.5:3b"]
    assert provider.loaded == []


def test_router_serializes_inference_across_capabilities() -> None:
    class ConcurrentProvider(ManagedProvider):
        def __init__(self) -> None:
            super().__init__({"qwen2.5:3b", VISION_MODEL_ID}, {})
            self.active_calls = 0
            self.max_active_calls = 0

        async def _run(self, result: str) -> str:
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
            try:
                await asyncio.sleep(0.01)
                return result
            finally:
                self.active_calls -= 1

        async def generate_for_model(self, model, prompt, response_schema) -> str:
            return await self._run("reasoning-ok")

        async def generate_vision_for_model(
            self, model, prompt, response_schema, image_bytes
        ) -> str:
            return await self._run("vision-ok")

    provider = ConcurrentProvider()
    router = ModelRouter(
        provider,
        default_model_ids={
            "reasoning": "qwen2.5:3b",
            "vision": VISION_MODEL_ID,
        },
    )

    async def run_concurrently() -> list[tuple[str, str]]:
        return await asyncio.gather(
            router.generate_reasoning("Explain this", {"type": "object"}),
            router.generate_vision("Interpret this image", {"type": "object"}, b"image"),
        )

    assert asyncio.run(run_concurrently()) == [
        ("reasoning-ok", "qwen2.5:3b"),
        ("vision-ok", VISION_MODEL_ID),
    ]
    assert provider.max_active_calls == 1


def test_residency_controls_require_installed_model() -> None:
    class ResidencyProvider(ManagedProvider):
        def __init__(self) -> None:
            super().__init__({"qwen2.5:3b"}, {})
            self.loaded: list[str] = []
            self.unloaded: list[str] = []

        async def load_model(self, model: str) -> None:
            self.loaded.append(model)

        async def unload_model(self, model: str) -> None:
            self.unloaded.append(model)

    provider = ResidencyProvider()
    residency = OllamaResidency(provider)  # type: ignore[arg-type]
    asyncio.run(residency.load("qwen2.5:3b"))
    asyncio.run(residency.unload("qwen2.5:3b"))
    assert provider.loaded == ["qwen2.5:3b"]
    assert provider.unloaded == ["qwen2.5:3b"]
    with pytest.raises(ProviderError):
        asyncio.run(residency.load("not-installed"))


def test_router_embed_uses_registry_and_reclaims_idle_vram() -> None:
    from core.inference.routing import EMBEDDING_MODEL_ID

    class EmbedProvider(ManagedProvider):
        def __init__(self) -> None:
            super().__init__({"qwen2.5:3b", EMBEDDING_MODEL_ID}, {"qwen2.5:3b": 2200})
            self.unloaded: list[str] = []
            self.loaded: list[str] = []
            self.embed_calls: list[tuple[list[str], str]] = []

        async def unload_model(self, model: str) -> None:
            self.unloaded.append(model)
            self.resident.pop(model, None)

        async def load_model(self, model: str) -> None:
            self.loaded.append(model)
            self.resident[model] = 768

        async def embed(self, inputs, model: str):
            self.embed_calls.append((list(inputs), model))
            return [[0.5, 0.5] for _ in inputs]

    provider = EmbedProvider()
    router = ModelRouter(provider, vram_budget_mib=2500)
    vectors, used_model = asyncio.run(router.embed(["chunk text"]))
    assert used_model == EMBEDDING_MODEL_ID
    assert vectors == [[0.5, 0.5]]
    assert provider.unloaded == ["qwen2.5:3b"]
    assert provider.loaded == [EMBEDDING_MODEL_ID]
    assert provider.embed_calls == [(["chunk text"], EMBEDDING_MODEL_ID)]
