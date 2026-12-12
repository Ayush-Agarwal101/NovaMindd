"""Bounded local model analysis, capability routing and residency-aware selection."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Iterator, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from core.inference.provider import OllamaProvider, ProviderError
from core.inference.resources import ResourceBudget


class TaskCategory(StrEnum):
    DOCUMENT = "document_processing"
    VISION = "vision"
    CODING = "coding"
    REASONING = "reasoning"


VISION_MODEL_ID = "qwen3-vl:2b-instruct-q4_K_M"
CODING_MODEL_ID = "qwen2.5-coder:7b"
EMBEDDING_MODEL_ID = "qwen3-embedding:0.6b"
EMBEDDING_CAPABILITY = "embedding"


class LatencyTier(IntEnum):
    INTERACTIVE = 0
    STANDARD = 1
    BATCH = 2


_CATEGORY_PATTERNS: tuple[tuple[TaskCategory, re.Pattern[str]], ...] = (
    (TaskCategory.VISION, re.compile(r"\b(image|photo|diagram|visual|vision|scan)\b", re.I)),
    (TaskCategory.CODING, re.compile(r"\b(code|coding|program|script|debug|function)\b", re.I)),
    (
        TaskCategory.DOCUMENT,
        re.compile(r"\b(document|pdf|page|citation|source|report|table)\b", re.I),
    ),
    (
        TaskCategory.REASONING,
        re.compile(r"\b(reason|analy[sz]e|compare|explain|infer|why)\b", re.I),
    ),
)


@dataclass(frozen=True, slots=True)
class TaskAnalysis:
    categories: frozenset[TaskCategory]
    required_capabilities: frozenset[str]
    latency_tier: LatencyTier = LatencyTier.STANDARD
    local_only: bool = True


def analyze_task(prompt: str, response_schema: dict[str, object] | None = None) -> TaskAnalysis:
    """Classify from bounded request text and trusted response-schema metadata."""
    categories = {
        category for category, pattern in _CATEGORY_PATTERNS if pattern.search(prompt[:8192])
    }
    schema_text = str(response_schema or {})[:4096].lower()
    if any(key in schema_text for key in ("claims", "citations", "evidence", "sections", "steps")):
        categories.add(TaskCategory.DOCUMENT)
    if not categories:
        categories.add(TaskCategory.REASONING)
    latency = (
        LatencyTier.INTERACTIVE
        if re.search(r"\b(quick|fast|immediate)\b", prompt[:8192], re.I)
        else LatencyTier.STANDARD
    )
    return TaskAnalysis(
        categories=frozenset(categories),
        required_capabilities=frozenset(category.value for category in categories),
        latency_tier=latency,
    )


@dataclass(frozen=True, slots=True)
class ModelManifest:
    model_id: str
    capabilities: frozenset[str]
    estimated_vram_mib: int
    latency_tier: LatencyTier
    local: bool = True
    enabled: bool = True
    fallback_priority: int = 100
    estimated_ram_mib: int | None = None

    def __post_init__(self) -> None:
        if (
            not self.model_id
            or len(self.model_id) > 128
            or any(ord(char) < 32 for char in self.model_id)
        ):
            raise ValueError("Model manifest identifier is invalid")
        if (
            not self.capabilities
            or self.estimated_vram_mib < 0
            or self.fallback_priority < 0
            or (self.estimated_ram_mib is not None and self.estimated_ram_mib < 0)
        ):
            raise ValueError("Model manifest capabilities and resource metadata are invalid")


class ModelRegistry:
    """Small in-code registry; add a manifest only after local evaluation."""

    def __init__(self, manifests: tuple[ModelManifest, ...] | None = None) -> None:
        configured = (
            manifests
            if manifests is not None
            else (
                ModelManifest(
                    model_id="qwen2.5:3b",
                    capabilities=frozenset(
                        {TaskCategory.DOCUMENT.value, TaskCategory.REASONING.value}
                    ),
                    estimated_vram_mib=2400,
                    estimated_ram_mib=4096,
                    latency_tier=LatencyTier.INTERACTIVE,
                    fallback_priority=0,
                ),
                ModelManifest(
                    model_id=VISION_MODEL_ID,
                    capabilities=frozenset(
                        {
                            TaskCategory.VISION.value,
                            TaskCategory.REASONING.value,
                            TaskCategory.DOCUMENT.value,
                        }
                    ),
                    # Conservative 8K-context estimate including weights, KV cache, and
                    # four-image vision workspace. This is not a measured model footprint.
                    estimated_vram_mib=4096,
                    # The CPU/RAM estimate covers model weights plus baseline cache and
                    # bounded image workspace; context growth adds KV delta separately.
                    estimated_ram_mib=6144,
                    latency_tier=LatencyTier.STANDARD,
                    fallback_priority=10,
                ),
                ModelManifest(
                    model_id=CODING_MODEL_ID,
                    capabilities=frozenset({TaskCategory.CODING.value}),
                    estimated_vram_mib=2400,
                    estimated_ram_mib=6144,
                    latency_tier=LatencyTier.INTERACTIVE,
                    fallback_priority=0,
                ),
                ModelManifest(
                    model_id=EMBEDDING_MODEL_ID,
                    capabilities=frozenset({EMBEDDING_CAPABILITY}),
                    estimated_vram_mib=768,
                    estimated_ram_mib=1536,
                    latency_tier=LatencyTier.BATCH,
                    fallback_priority=0,
                ),
            )
        )
        if len({entry.model_id for entry in configured}) != len(configured):
            raise ValueError("Model registry identifiers must be unique")
        self._models = {entry.model_id: entry for entry in configured}

    def entries(self) -> tuple[ModelManifest, ...]:
        return tuple(self._models.values())


@dataclass(frozen=True, slots=True)
class RuntimeSnapshot:
    installed_models: frozenset[str]
    resident_vram_mib: dict[str, int | None]
    vram_budget_mib: int | None
    permitted_model_ids: frozenset[str] | None = None
    available_vram_mib: int | None = None
    available_ram_mib: int | None = None
    ram_reserve_mib: int = 2048
    resource_telemetry: bool = False


def joint_vision_context_size(
    runtime: RuntimeSnapshot, manifest: ModelManifest, image_count: int
) -> int:
    """Choose a larger joint-Vision context only when measured headroom covers its KV delta."""
    base_context = 8192
    if not runtime.resource_telemetry or not 2 <= image_count <= 4:
        return base_context

    # Qwen3-VL-2B: 28 layers × K/V × 8 heads × 128 dimensions × fp16.
    # This is an incremental KV-cache estimate above the model's existing 8K admission estimate.
    kv_bytes_per_token = 28 * 2 * 8 * 128 * 2
    resident_ids = frozenset(runtime.resident_vram_mib)
    resident_known = all(value is not None for value in runtime.resident_vram_mib.values())
    resident_vram = (
        sum(value for value in runtime.resident_vram_mib.values() if value is not None)
        if resident_known
        else None
    )
    model_resident = manifest.model_id in resident_ids
    max_context = base_context
    for context in (10_240, 12_288, 14_336, 16_384):
        kv_delta_mib = (
            (context - base_context) * kv_bytes_per_token + (1024 * 1024 - 1)
        ) // (1024 * 1024)
        gpu_fits = False
        if (
            resident_vram is not None
            and runtime.vram_budget_mib is not None
            and runtime.available_vram_mib is not None
        ):
            additional_vram = kv_delta_mib + (
                0 if model_resident else manifest.estimated_vram_mib
            )
            gpu_fits = (
                resident_vram + additional_vram <= runtime.vram_budget_mib
                and additional_vram <= runtime.available_vram_mib
            )
        estimated_ram = manifest.estimated_ram_mib or manifest.estimated_vram_mib
        additional_ram = kv_delta_mib + (0 if model_resident else estimated_ram)
        ram_fits = (
            runtime.available_ram_mib is not None
            and runtime.available_ram_mib
            >= additional_ram + runtime.ram_reserve_mib
        )
        if gpu_fits or ram_fits:
            max_context = context
    return max_context


class ModelInferenceTrace(BaseModel):
    """Observed router and runtime facts for one inference attempt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pipeline: Literal["document", "vision", "reasoning", "coding"]
    request_id: str = Field(min_length=1, max_length=128)
    model_id: str | None = Field(default=None, max_length=128)
    selected_by_router: bool
    resident_before: bool | None
    residency_checked_before_at: datetime | None
    resident_after: bool | None
    residency_checked_after_at: datetime | None
    inference_started_at: datetime | None
    completed_at: datetime
    duration_ms: int | None = Field(default=None, ge=0)
    used_for_inference: bool
    status: Literal["completed", "failed"]
    error_code: str | None = Field(default=None, max_length=64)


class PipelineExecutionTrace(BaseModel):
    """Final execution state for a pipeline stage in a composed workflow."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pipeline: Literal["document", "vision", "reasoning", "coding"]
    request_id: str | None = Field(default=None, max_length=128)
    status: Literal["completed", "failed", "skipped"]
    error_code: str | None = Field(default=None, max_length=64)
    model_trace: list[ModelInferenceTrace] = Field(default_factory=list, max_length=128)


@dataclass(slots=True)
class _TraceSession:
    events: list[ModelInferenceTrace]


@dataclass(frozen=True, slots=True)
class InferenceTraceCapture:
    _session: _TraceSession
    start_index: int
    is_root: bool

    @property
    def events(self) -> list[ModelInferenceTrace]:
        return self._session.events[self.start_index :]


@dataclass(frozen=True, slots=True)
class _TraceBinding:
    session: _TraceSession
    pipeline: Literal["document", "vision", "reasoning", "coding"]
    request_id: str


_active_trace: contextvars.ContextVar[_TraceBinding | None] = contextvars.ContextVar(
    "sovereignai_inference_trace", default=None
)
_router_execution_lock = asyncio.Lock()
_runtime_activity_lock = threading.Lock()
logger = logging.getLogger("sovereignai.inference")
_active_inferences: dict[str, dict[str, object]] = {}
_last_inference: dict[str, object] | None = None
_active_workflow_stages: dict[str, dict[str, object]] = {}


def set_runtime_workflow_stage(request_id: str, stage_id: str, pipeline: str) -> None:
    """Publish the currently executing workflow stage for the local runtime panel."""
    with _runtime_activity_lock:
        _active_workflow_stages[request_id] = {
            "request_id": request_id,
            "stage_id": stage_id,
            "pipeline": pipeline,
            "started_at": datetime.now(UTC).isoformat(),
        }


def clear_runtime_workflow_stage(request_id: str) -> None:
    with _runtime_activity_lock:
        _active_workflow_stages.pop(request_id, None)


def runtime_activity_snapshot() -> dict[str, object]:
    """Return observed router activity, without deriving events from residency changes."""
    with _runtime_activity_lock:
        return {
            "active_inferences": [dict(item) for item in _active_inferences.values()],
            "last_inference": dict(_last_inference) if _last_inference else None,
            "workflow_stages": [dict(item) for item in _active_workflow_stages.values()],
        }


def _begin_runtime_inference(
    key: str, pipeline: str, request_id: str | None, model_id: str
) -> None:
    with _runtime_activity_lock:
        _active_inferences[key] = {
            "request_id": request_id,
            "pipeline": pipeline,
            "model_id": model_id,
            "started_at": datetime.now(UTC).isoformat(),
        }


def _finish_runtime_inference(key: str) -> None:
    with _runtime_activity_lock:
        _active_inferences.pop(key, None)


def _safe_error_code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code):
        return code
    return "inference_failed"


@contextmanager
def inference_trace_scope(
    pipeline: Literal["document", "vision", "reasoning", "coding"], request_id: str
) -> Iterator[InferenceTraceCapture]:
    """Collect router events; nested pipeline calls share their parent request session."""
    parent = _active_trace.get()
    session = parent.session if parent else _TraceSession(events=[])
    capture = InferenceTraceCapture(session, len(session.events), parent is None)
    token = _active_trace.set(_TraceBinding(session, pipeline, request_id))
    try:
        yield capture
    finally:
        _active_trace.reset(token)


def select_model(
    analysis: TaskAnalysis, registry: ModelRegistry, runtime: RuntimeSnapshot
) -> ModelManifest:
    """Four-stage output: choose only registered, local, available, permitted models."""
    eligible: list[ModelManifest] = []
    rejected = {
        "manifest_disabled_or_nonlocal": 0,
        "capability_mismatch": 0,
        "latency_constraint": 0,
        "not_installed": 0,
        "not_permitted": 0,
        "resource_limit": 0,
    }
    resident_ids = frozenset(runtime.resident_vram_mib)
    resident_values_known = all(value is not None for value in runtime.resident_vram_mib.values())
    resident_total = (
        sum(value for value in runtime.resident_vram_mib.values() if value is not None)
        if resident_values_known
        else None
    )
    for manifest in registry.entries():
        if not manifest.enabled or (analysis.local_only and not manifest.local):
            rejected["manifest_disabled_or_nonlocal"] += 1
            continue
        if not analysis.required_capabilities <= manifest.capabilities:
            rejected["capability_mismatch"] += 1
            continue
        if manifest.latency_tier > analysis.latency_tier:
            rejected["latency_constraint"] += 1
            continue
        if manifest.model_id not in runtime.installed_models:
            rejected["not_installed"] += 1
            continue
        if (
            runtime.permitted_model_ids is not None
            and manifest.model_id not in runtime.permitted_model_ids
        ):
            rejected["not_permitted"] += 1
            continue
        resident_target_vram = runtime.resident_vram_mib.get(manifest.model_id)
        additional_vram = (
            max(0, manifest.estimated_vram_mib - resident_target_vram)
            if resident_target_vram is not None
            else manifest.estimated_vram_mib
        )
        needed = resident_total + additional_vram if resident_total is not None else None
        if runtime.resource_telemetry:
            gpu_limit = runtime.vram_budget_mib
            available_gpu = runtime.available_vram_mib
            if (
                gpu_limit is None
                or available_gpu is None
                or resident_total is None
                or needed is None
            ):
                vram_fits = False
            else:
                vram_fits = (
                    needed <= gpu_limit
                    and additional_vram <= available_gpu
                )
            estimated_ram = manifest.estimated_ram_mib or manifest.estimated_vram_mib
            extra_ram = (
                max(512, estimated_ram // 4)
                if manifest.model_id in resident_ids
                else estimated_ram
            )
            ram_fits = (
                runtime.available_ram_mib is not None
                and runtime.available_ram_mib >= extra_ram + runtime.ram_reserve_mib
            )
            ram_headroom = (
                runtime.available_ram_mib is None
                or runtime.available_ram_mib >= runtime.ram_reserve_mib + 512
            )
            if not ram_headroom or (not vram_fits and not ram_fits):
                rejected["resource_limit"] += 1
                continue
        elif (
            runtime.vram_budget_mib is not None
            and (needed is None or needed > runtime.vram_budget_mib)
        ):
            rejected["resource_limit"] += 1
            continue
        eligible.append(manifest)
    if not eligible:
        diagnostics = {reason: min(count, 999) for reason, count in rejected.items() if count}
        if not diagnostics:
            diagnostics = {"no_registered_candidates": 1}
        raise ProviderError(
            "no_eligible_model",
            "No installed local model satisfies this task's capabilities and constraints.",
            diagnostics=diagnostics,
        )
    eligible.sort(
        key=lambda model: (
            0 if model.model_id in runtime.resident_vram_mib else 1,
            model.fallback_priority,
            model.model_id,
        )
    )
    return eligible[0]


class _ManagedOllama(Protocol):
    model: str

    async def list_installed_models(self) -> set[str]: ...

    async def list_resident_models(self) -> dict[str, int]: ...

    async def list_runtime_models(self) -> dict[str, int | None]: ...

    async def generate_for_model(
        self, model: str, prompt: str, response_schema: dict[str, object]
    ) -> str: ...

    async def generate_vision_for_model(
        self,
        model: str,
        prompt: str,
        response_schema: dict[str, object],
        image_bytes: bytes | Sequence[bytes],
    ) -> str: ...


class ModelRouter:
    """Routes structured generation through live Ollama availability/residency data."""

    def __init__(
        self,
        provider: _ManagedOllama,
        *,
        registry: ModelRegistry | None = None,
        vram_budget_mib: int | None = None,
        permitted_model_ids: frozenset[str] | None = None,
        default_model_ids: dict[str, str | None] | None = None,
        resource_budget_provider: Callable[[], Awaitable[ResourceBudget]] | None = None,
    ) -> None:
        self.provider = provider
        self.model = provider.model
        self.registry = registry or ModelRegistry()
        self.vram_budget_mib = vram_budget_mib
        self.permitted_model_ids = permitted_model_ids
        self.default_model_ids = default_model_ids or {}
        self.resource_budget_provider = resource_budget_provider

    async def _read_residency(self) -> dict[str, int | None]:
        list_runtime = getattr(self.provider, "list_runtime_models", None)
        if callable(list_runtime):
            return await list_runtime()
        return await self.provider.list_resident_models()

    async def _runtime_snapshot(
        self,
        installed: frozenset[str],
        resident: dict[str, int | None],
        permitted: frozenset[str] | None,
    ) -> RuntimeSnapshot:
        if self.resource_budget_provider is None:
            return RuntimeSnapshot(installed, resident, self.vram_budget_mib, permitted)
        budget = await self.resource_budget_provider()
        return RuntimeSnapshot(
            installed,
            resident,
            budget.effective_budget_mib,
            permitted,
            available_vram_mib=budget.available_vram_mib,
            available_ram_mib=budget.ram_available_mib,
            resource_telemetry=True,
        )

    async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
        analysis = analyze_task(prompt, response_schema)
        pipeline = "document" if TaskCategory.DOCUMENT in analysis.categories else "reasoning"
        output, _ = await self._generate_routed(pipeline, analysis, prompt, response_schema)
        return output

    async def generate_document(self, prompt: str, response_schema: dict[str, object]) -> str:
        """Route a Document operation using its declared capability, never prompt text."""
        analysis = TaskAnalysis(
            categories=frozenset({TaskCategory.DOCUMENT}),
            required_capabilities=frozenset({TaskCategory.DOCUMENT.value}),
            latency_tier=LatencyTier.STANDARD,
        )
        output, _ = await self._generate_routed("document", analysis, prompt, response_schema)
        return output

    async def generate_coding(
        self, prompt: str, response_schema: dict[str, object]
    ) -> tuple[str, str]:
        """Select only an installed, permitted Coding manifest within the local budget."""
        analysis = TaskAnalysis(
            categories=frozenset({TaskCategory.CODING}),
            required_capabilities=frozenset({TaskCategory.CODING.value}),
            latency_tier=LatencyTier.INTERACTIVE,
        )
        return await self._generate_routed("coding", analysis, prompt, response_schema)

    async def generate_reasoning(
        self, prompt: str, response_schema: dict[str, object]
    ) -> tuple[str, str]:
        """Route orchestration synthesis through the configured local Reasoning default."""
        analysis = TaskAnalysis(
            categories=frozenset({TaskCategory.REASONING}),
            required_capabilities=frozenset({TaskCategory.REASONING.value}),
            latency_tier=LatencyTier.STANDARD,
        )
        return await self._generate_routed("reasoning", analysis, prompt, response_schema)

    async def generate_vision(
        self, prompt: str, response_schema: dict[str, object], image_bytes: bytes | Sequence[bytes]
    ) -> tuple[str, str]:
        """Route image inference only to an installed registered local vision model."""
        analysis = TaskAnalysis(
            categories=frozenset({TaskCategory.VISION}),
            required_capabilities=frozenset({TaskCategory.VISION.value}),
            latency_tier=LatencyTier.STANDARD,
        )
        return await self._generate_routed(
            "vision", analysis, prompt, response_schema, image_bytes=image_bytes
        )

    async def embed(
        self,
        inputs: Sequence[str],
        *,
        model_id: str | None = None,
    ) -> tuple[list[list[float]], str]:
        """Select and admit an embedding model from the registry, then generate vectors."""
        embed_fn = getattr(self.provider, "embed", None)
        if not callable(embed_fn):
            raise ProviderError(
                "embedding_model_unavailable", "The local embedding model is unavailable."
            )
        analysis = TaskAnalysis(
            categories=frozenset(),
            required_capabilities=frozenset({EMBEDDING_CAPABILITY}),
            latency_tier=LatencyTier.BATCH,
            local_only=True,
        )
        permitted = frozenset({model_id}) if model_id else self.permitted_model_ids
        async with _router_execution_lock:
            installed = frozenset(await self.provider.list_installed_models())
            selected, _, _, _ = await self._admit_model(analysis, installed, permitted)
            vectors = await embed_fn(inputs, model=selected.model_id)
            return vectors, selected.model_id

    async def _admit_model(
        self,
        analysis: TaskAnalysis,
        installed_models: frozenset[str],
        permitted: frozenset[str] | None,
    ) -> tuple[ModelManifest, dict[str, int | None], RuntimeSnapshot, datetime]:
        resident = await self._read_residency()
        resident_checked_at = datetime.now(UTC)
        runtime = await self._runtime_snapshot(installed_models, resident, permitted)
        try:
            selected = select_model(analysis, self.registry, runtime)
        except ProviderError as admission_error:
            if (
                admission_error.code != "no_eligible_model"
                or "resource_limit" not in admission_error.diagnostics
            ):
                raise
            selected, resident = await self._reclaim_idle_models(
                analysis,
                installed_models,
                resident,
                permitted,
                admission_error,
            )
            resident_checked_at = datetime.now(UTC)
            runtime = await self._runtime_snapshot(installed_models, resident, permitted)
            if selected.model_id not in resident:
                load_model = getattr(self.provider, "load_model", None)
                unload_model = getattr(self.provider, "unload_model", None)
                if not callable(load_model) or not callable(unload_model):
                    raise admission_error
                await load_model(selected.model_id)
                resident = await self._read_residency()
                resident_checked_at = datetime.now(UTC)
                runtime = await self._runtime_snapshot(installed_models, resident, permitted)
                try:
                    selected = select_model(analysis, self.registry, runtime)
                except ProviderError:
                    await unload_model(selected.model_id)
                    raise admission_error
        return selected, resident, runtime, resident_checked_at

    async def _generate_routed(
        self,
        pipeline: Literal["document", "vision", "reasoning", "coding"],
        analysis: TaskAnalysis,
        prompt: str,
        response_schema: dict[str, object],
        *,
        image_bytes: bytes | Sequence[bytes] | None = None,
    ) -> tuple[str, str]:
        # Keep model admission, residency changes and inference sequential across
        # router instances so reclamation cannot unload a model another call uses.
        async with _router_execution_lock:
            return await self._generate_routed_sequential(
                pipeline, analysis, prompt, response_schema, image_bytes=image_bytes
            )

    async def _generate_routed_sequential(
        self,
        pipeline: Literal["document", "vision", "reasoning", "coding"],
        analysis: TaskAnalysis,
        prompt: str,
        response_schema: dict[str, object],
        *,
        image_bytes: bytes | Sequence[bytes] | None = None,
    ) -> tuple[str, str]:
        binding = _active_trace.get()
        # The routed operation owns its capability and trace label. An enclosing
        # workflow scope may be labeled with a different stage (for example, the
        # workflow's initial Reasoning scope), but must not relabel this call.
        trace_pipeline = pipeline
        request_id = binding.request_id if binding else None
        selected: ModelManifest | None = None
        resident: dict[str, int | None] | None = None
        runtime: RuntimeSnapshot | None = None
        resident_checked_at: datetime | None = None
        inference_started_at: datetime | None = None
        inference_completed_at: datetime | None = None
        started_clock: float | None = None
        activity_key: str | None = None
        used = False
        try:
            configured_default = self.default_model_ids.get(pipeline)
            if self.default_model_ids and not configured_default:
                raise ProviderError(
                    "model_default_unconfigured",
                    f"No default model is configured for {pipeline}.",
                )
            installed_models = frozenset(await self.provider.list_installed_models())
            permitted = (
                frozenset({configured_default}) if configured_default else self.permitted_model_ids
            )
            selected, resident, runtime, resident_checked_at = await self._admit_model(
                analysis, installed_models, permitted
            )
            if image_bytes is not None:
                image_sizes = (
                    [len(image_bytes)]
                    if isinstance(image_bytes, bytes)
                    else [len(image) for image in image_bytes]
                )
                logger.info(
                    "Vision provider request request_id=%s model_id=%s image_count=%d "
                    "decoded_image_bytes=%s",
                    request_id or "unknown",
                    selected.model_id,
                    len(image_sizes),
                    image_sizes,
                )
            if image_bytes is None:

                async def invoke() -> str:
                    coding_generator = getattr(
                        self.provider, "generate_for_model_with_timeout", None
                    )
                    coding_timeout = getattr(self.provider, "coding_timeout_seconds", None)
                    if pipeline == "coding" and callable(coding_generator):
                        return await coding_generator(
                            selected.model_id,
                            prompt,
                            response_schema,
                            timeout_seconds=coding_timeout,
                        )
                    return await self.provider.generate_for_model(
                        selected.model_id, prompt, response_schema
                    )
            else:
                generate_vision = getattr(self.provider, "generate_vision_for_model", None)
                if generate_vision is None:
                    raise ProviderError(
                        "vision_provider_unavailable",
                        "The configured local provider cannot accept images.",
                    )

                async def invoke() -> str:
                    if (
                        isinstance(self.provider, OllamaProvider)
                        and not isinstance(image_bytes, bytes)
                        and len(image_bytes) > 1
                    ):
                        context_size = joint_vision_context_size(
                            runtime or RuntimeSnapshot(installed_models, resident or {}, None),
                            selected,
                            len(image_bytes),
                        )
                        logger.info(
                            "Joint Vision resource context request_id=%s model_id=%s "
                            "image_count=%d num_ctx=%d num_predict=4096",
                            request_id or "unknown",
                            selected.model_id,
                            len(image_bytes),
                            context_size,
                        )
                        return await generate_vision(
                            selected.model_id,
                            prompt,
                            response_schema,
                            image_bytes,
                            num_ctx=context_size,
                        )
                    return await generate_vision(
                        selected.model_id, prompt, response_schema, image_bytes
                    )
        except Exception as exc:
            self._record_trace(
                binding,
                pipeline=trace_pipeline,
                request_id=request_id,
                selected=selected,
                resident_before=resident,
                residency_checked_before_at=resident_checked_at,
                resident_after=None,
                residency_checked_after_at=None,
                inference_started_at=None,
                inference_completed_at=None,
                duration_ms=None,
                used=False,
                status="failed",
                error_code=_safe_error_code(exc),
            )
            raise

        inference_started_at = datetime.now(UTC)
        started_clock = time.perf_counter()
        activity_key = f"{request_id or pipeline}:{time.perf_counter_ns()}"
        _begin_runtime_inference(activity_key, trace_pipeline, request_id, selected.model_id)
        try:
            output = await invoke()
        except BaseException as exc:
            status: Literal["completed", "failed"] = "failed"
            inference_completed_at = datetime.now(UTC)
            error_code = (
                "inference_cancelled"
                if type(exc).__name__ == "CancelledError"
                else _safe_error_code(exc)
            )
            raise
        else:
            status = "completed"
            error_code = None
            used = True
            inference_completed_at = datetime.now(UTC)
        finally:
            duration_ms = max(0, round((time.perf_counter() - started_clock) * 1000))
            if activity_key is not None:
                _finish_runtime_inference(activity_key)
            resident_after: dict[str, int | None] | None = None
            resident_after_checked_at: datetime | None = None
            if binding is not None:
                try:
                    resident_after = await self._read_residency()
                    resident_after_checked_at = datetime.now(UTC)
                except Exception:
                    resident_after = None
            self._record_trace(
                binding,
                pipeline=trace_pipeline,
                request_id=request_id,
                selected=selected,
                resident_before=resident,
                residency_checked_before_at=resident_checked_at,
                resident_after=resident_after,
                residency_checked_after_at=resident_after_checked_at,
                inference_started_at=inference_started_at,
                inference_completed_at=inference_completed_at,
                duration_ms=duration_ms,
                used=used,
                status=status,
                error_code=error_code,
            )
        return output, selected.model_id

    async def _reclaim_idle_models(
        self,
        analysis: TaskAnalysis,
        installed_models: frozenset[str],
        resident: dict[str, int | None],
        permitted: frozenset[str] | None,
        admission_error: ProviderError,
    ) -> tuple[ModelManifest, dict[str, int | None]]:
        """Free only idle resident models, rechecking the original budget each time."""
        unload_model = getattr(self.provider, "unload_model", None)
        if not callable(unload_model):
            raise admission_error

        estimated_headroom = max(
            (manifest.estimated_vram_mib for manifest in self.registry.entries()), default=0
        )
        resident_total = sum(
            value
            if value is not None
            else next(
                (
                    manifest.estimated_vram_mib
                    for manifest in self.registry.entries()
                    if manifest.model_id == model_id
                ),
                estimated_headroom,
            )
            for model_id, value in resident.items()
        )
        relaxed_runtime = RuntimeSnapshot(
            installed_models,
            resident,
            max(self.vram_budget_mib or 0, resident_total + estimated_headroom),
            permitted,
        )
        try:
            otherwise_eligible = select_model(analysis, self.registry, relaxed_runtime)
        except ProviderError:
            raise admission_error

        with _runtime_activity_lock:
            active_models = {
                item.get("model_id") for item in _active_inferences.values()
            }
        unloadable = [
            model_id
            for model_id in resident
            if model_id in installed_models and model_id not in active_models
        ]
        # Preserve the otherwise-selected model while freeing other idle models;
        # unload it only as a last resort if its current residency blocks admission.
        unloadable.sort(key=lambda model_id: (model_id == otherwise_eligible.model_id, model_id))
        for model_id in unloadable:
            await unload_model(model_id)
            resident = await self._read_residency()
            try:
                selected = select_model(
                    analysis,
                    self.registry,
                    await self._runtime_snapshot(installed_models, resident, permitted),
                )
            except ProviderError as retry_error:
                if (
                    retry_error.code == "no_eligible_model"
                    and "resource_limit" in retry_error.diagnostics
                ):
                    continue
                raise
            return selected, resident
        raise admission_error

    @staticmethod
    def _record_trace(
        binding: _TraceBinding | None,
        *,
        pipeline: Literal["document", "vision", "reasoning", "coding"],
        request_id: str | None,
        selected: ModelManifest | None,
        resident_before: dict[str, int | None] | None,
        residency_checked_before_at: datetime | None,
        resident_after: dict[str, int | None] | None,
        residency_checked_after_at: datetime | None,
        inference_started_at: datetime | None,
        inference_completed_at: datetime | None,
        duration_ms: int | None,
        used: bool,
        status: Literal["completed", "failed"],
        error_code: str | None,
    ) -> None:
        global _last_inference
        if binding is None or request_id is None:
            return
        event = ModelInferenceTrace(
            pipeline=pipeline,
            request_id=request_id,
            model_id=selected.model_id if selected else None,
            selected_by_router=selected is not None,
            resident_before=(selected.model_id in resident_before)
            if selected and resident_before is not None
            else None,
            residency_checked_before_at=residency_checked_before_at,
            resident_after=(selected.model_id in resident_after)
            if selected and resident_after is not None
            else None,
            residency_checked_after_at=residency_checked_after_at,
            inference_started_at=inference_started_at,
            completed_at=inference_completed_at or datetime.now(UTC),
            duration_ms=duration_ms,
            used_for_inference=used,
            status=status,
            error_code=error_code,
        )
        with _runtime_activity_lock:
            _last_inference = {
                "pipeline": event.pipeline,
                "request_id": event.request_id,
                "model_id": event.model_id,
                "selected_by_router": event.selected_by_router,
                "used_for_inference": event.used_for_inference,
                "status": event.status,
                "error_code": event.error_code,
                "started_at": event.inference_started_at.isoformat()
                if event.inference_started_at
                else None,
                "completed_at": event.completed_at.isoformat(),
                "duration_ms": event.duration_ms,
            }
        binding.session.events.append(event)


class OllamaResidency:
    """Explicit local load/unload controls; calls cannot pull an uninstalled model."""

    def __init__(self, provider: OllamaProvider) -> None:
        self.provider = provider

    async def load(self, model: str) -> None:
        if model not in await self.provider.list_installed_models():
            raise ProviderError("model_unavailable", "Cannot load a model not installed locally.")
        await self.provider.load_model(model)

    async def unload(self, model: str) -> None:
        if model not in await self.provider.list_installed_models():
            raise ProviderError("model_unavailable", "Cannot unload a model not installed locally.")
        await self.provider.unload_model(model)
