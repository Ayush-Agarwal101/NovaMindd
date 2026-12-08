from __future__ import annotations

import asyncio

import pytest

import core.inference.resources as resource_module
from core.inference.resources import (
    HostResources,
    detect_host_resources,
    parse_nvidia_smi_csv,
    resolve_resource_budget,
)
from core.inference.routing import (
    LatencyTier,
    ModelManifest,
    ModelRegistry,
    RuntimeSnapshot,
    TaskAnalysis,
    TaskCategory,
    joint_vision_context_size,
    select_model,
)
from core.inference.provider import ProviderError


def test_gpu_telemetry_parser_combines_multiple_devices_and_rejects_missing_values() -> None:
    assert parse_nvidia_smi_csv(
        "NVIDIA RTX 4050 Laptop GPU, 6144, 4096\nNVIDIA RTX A2000, 8192, 2048\n"
    ) == ("NVIDIA RTX 4050 Laptop GPU, NVIDIA RTX A2000", 14336, 6144)
    assert parse_nvidia_smi_csv("NVIDIA RTX 4050, N/A, 4096") is None
    assert parse_nvidia_smi_csv("") is None


def test_automatic_and_manual_budgets_respect_reserve_and_detected_capacity() -> None:
    host = HostResources(
        gpu_name="NVIDIA RTX 4050 Laptop GPU",
        gpu_total_mib=6144,
        gpu_free_mib=3800,
        gpu_status="available",
    )
    automatic = resolve_resource_budget(
        host, mode="automatic", reserve_mib=1024, manual_budget_mib=4096
    )
    manual = resolve_resource_budget(
        host, mode="manual", reserve_mib=1024, manual_budget_mib=3072
    )
    assert automatic.effective_budget_mib == 5120
    assert automatic.available_vram_mib == 3800
    assert manual.effective_budget_mib == 3072
    assert manual.configured_budget_mib == 3072


def test_missing_gpu_telemetry_stays_unknown_without_inventing_capacity() -> None:
    budget = resolve_resource_budget(
        HostResources(ram_total_mib=16384, ram_available_mib=10000, ram_status="available"),
        mode="automatic",
        reserve_mib=1024,
        manual_budget_mib=4096,
    )
    assert budget.effective_budget_mib is None
    assert budget.available_vram_mib is None
    assert budget.gpu_total_mib is None
    assert budget.gpu_status == "unavailable"


def test_gpu_detection_failure_keeps_capacity_unknown_and_retains_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resource_module.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")

    async def cannot_start(*_args, **_kwargs):
        raise OSError("driver unavailable")

    monkeypatch.setattr(resource_module.asyncio, "create_subprocess_exec", cannot_start)
    monkeypatch.setattr(resource_module, "read_host_ram", lambda: (16384, 9000))

    resources = asyncio.run(detect_host_resources())

    assert resources.gpu_status == "unavailable"
    assert resources.gpu_total_mib is None
    assert resources.gpu_free_mib is None
    assert resources.ram_available_mib == 9000


def test_model_admission_allows_ollama_partial_gpu_offload_when_ram_is_safe() -> None:
    manifest = ModelManifest(
        "vision-model",
        frozenset({TaskCategory.VISION.value}),
        4096,
        LatencyTier.STANDARD,
        estimated_ram_mib=6144,
    )
    registry = ModelRegistry((manifest,))
    analysis = TaskAnalysis(
        frozenset({TaskCategory.VISION}), frozenset({TaskCategory.VISION.value})
    )
    selected = select_model(
        analysis,
        registry,
        RuntimeSnapshot(
            frozenset({"vision-model"}),
            {},
            5120,
            available_vram_mib=768,
            available_ram_mib=10000,
            resource_telemetry=True,
        ),
    )
    assert selected.model_id == "vision-model"


def test_cpu_fallback_is_denied_when_available_ram_cannot_fit_model_and_reserve() -> None:
    manifest = ModelManifest(
        "vision-model",
        frozenset({TaskCategory.VISION.value}),
        4096,
        LatencyTier.STANDARD,
        estimated_ram_mib=6144,
    )
    with pytest.raises(ProviderError) as raised:
        select_model(
            TaskAnalysis(
                frozenset({TaskCategory.VISION}),
                frozenset({TaskCategory.VISION.value}),
            ),
            ModelRegistry((manifest,)),
            RuntimeSnapshot(
                frozenset({"vision-model"}),
                {},
                None,
                available_vram_mib=None,
                available_ram_mib=7000,
                resource_telemetry=True,
            ),
        )
    assert raised.value.diagnostics["resource_limit"] == 1


def test_joint_vision_context_grows_only_with_measured_memory_headroom() -> None:
    manifest = ModelManifest(
        "vision-model",
        frozenset({TaskCategory.VISION.value}),
        4096,
        LatencyTier.STANDARD,
        estimated_ram_mib=6144,
    )
    ample = RuntimeSnapshot(
        frozenset({"vision-model"}),
        {},
        6144,
        available_vram_mib=6144,
        available_ram_mib=16000,
        resource_telemetry=True,
    )
    constrained = RuntimeSnapshot(
        frozenset({"vision-model"}),
        {},
        5120,
        available_vram_mib=4500,
        available_ram_mib=8500,
        resource_telemetry=True,
    )
    unknown = RuntimeSnapshot(frozenset({"vision-model"}), {}, None)

    assert joint_vision_context_size(ample, manifest, 2) == 16384
    assert joint_vision_context_size(constrained, manifest, 2) == 10240
    assert joint_vision_context_size(unknown, manifest, 2) == 8192
    assert joint_vision_context_size(ample, manifest, 1) == 8192
