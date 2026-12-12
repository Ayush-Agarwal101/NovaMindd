from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

import apps.api.sovereign_api.main as api_main
from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from core.control_plane.connectivity import NetworkStatus
from core.control_plane.platform_settings import PlatformSettings, PlatformSettingsStore
from core.inference.resources import HostResources
from core.inference.routing import EMBEDDING_CAPABILITY, EMBEDDING_MODEL_ID, ModelRegistry
from tests.helpers import TEST_TOKEN, FakeProvider, SyncASGITestClient


class PlatformProvider(FakeProvider):
    model = "qwen2.5:3b"
    registry = ModelRegistry()

    def __init__(self) -> None:
        super().__init__()
        self.installed = {
            "qwen2.5:3b",
            "qwen3-vl:2b-instruct-q4_K_M",
            EMBEDDING_MODEL_ID,
            "unregistered:model",
        }
        self.deleted: list[str] = []
        self.embedding_call: tuple[list[str], str] | None = None

    async def list_installed_models(self) -> set[str]:
        return self.installed

    async def list_resident_models(self) -> dict[str, int]:
        return {}

    async def embed(self, inputs: list[str], model: str) -> list[list[float]]:
        self.embedding_call = (inputs, model)
        return [[0.1, 0.2, 0.3]]

    async def delete_model(self, model_id: str) -> None:
        self.deleted.append(model_id)
        self.installed.remove(model_id)


def test_platform_settings_persist_atomically_with_private_mode(tmp_path: Path) -> None:
    path = tmp_path / "private" / "platform-settings.json"
    store = PlatformSettingsStore(path)
    initial = store.read()
    assert initial.default_models == {
        "document": "qwen2.5:3b",
        "vision": "qwen3-vl:2b-instruct-q4_K_M",
        "coding": "qwen2.5-coder:7b",
        "reasoning": "qwen2.5:3b",
    }
    changed = initial.model_copy(
        update={"default_models": {**initial.default_models, "reasoning": "qwen2.5:3b"}}
    )
    store.write(changed)
    assert store.read() == changed
    assert path.stat().st_mode & 0o077 == 0
    assert path.parent.stat().st_mode & 0o077 == 0


def test_resource_settings_api_persists_manual_budget_and_validates_detected_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def detected():
        return HostResources(
            gpu_name="NVIDIA RTX 4050 Laptop GPU",
            gpu_total_mib=6144,
            gpu_free_mib=4096,
            gpu_status="available",
            ram_total_mib=16384,
            ram_available_mib=10000,
            ram_status="available",
        )

    monkeypatch.setattr(api_main, "detect_host_resources", detected)
    settings = Settings(data_dir=tmp_path / "private")
    app = create_app(settings, PlatformProvider(), api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        initial = client.get("/api/platform/resource-settings")
        saved = client.put(
            "/api/platform/resource-settings",
            json={"mode": "manual", "manual_vram_budget_mib": 4096, "vram_reserve_mib": 1024},
        )
        rejected = client.put(
            "/api/platform/resource-settings",
            json={"mode": "manual", "manual_vram_budget_mib": 5632, "vram_reserve_mib": 1024},
        )

    assert initial.status_code == 200
    assert initial.json()["mode"] == "automatic"
    assert saved.status_code == 200
    assert saved.json() == {
        "mode": "manual",
        "manual_vram_budget_mib": 4096,
        "vram_reserve_mib": 1024,
    }
    assert rejected.status_code == 422
    persisted = PlatformSettingsStore(settings.data_dir / "platform-settings.json").read()
    assert persisted.resource_mode == "manual"
    assert persisted.manual_vram_budget_mib == 4096
    assert persisted.vram_reserve_mib == 1024


def test_resource_settings_allow_unknown_gpu_but_report_no_effective_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unavailable():
        return HostResources(ram_total_mib=16384, ram_available_mib=10000, ram_status="available")

    monkeypatch.setattr(api_main, "detect_host_resources", unavailable)
    app = create_app(Settings(data_dir=tmp_path / "private"), PlatformProvider(), api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        updated = client.put(
            "/api/platform/resource-settings",
            json={"mode": "manual", "manual_vram_budget_mib": 4096, "vram_reserve_mib": 1024},
        )
        runtime = client.get("/api/platform/runtime")

    assert updated.status_code == 200
    assert runtime.status_code == 200
    assert runtime.json()["resources"]["gpu_total_mib"] is None
    assert runtime.json()["resources"]["effective_budget_mib"] is None
    assert runtime.json()["resources"]["ram_available_mib"] == 10000


@pytest.mark.parametrize(
    "permission",
    ["allow_model_downloads", "allow_python_package_install"],
)
def test_unimplemented_network_operations_cannot_be_enabled(permission: str) -> None:
    with pytest.raises(ValidationError, match="not implemented"):
        PlatformSettings(**{permission: True})


def test_application_internet_permission_is_a_live_platform_setting() -> None:
    assert PlatformSettings(allow_internet=True).allow_internet is True


def test_invalid_persisted_settings_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "private" / "platform-settings.json"
    path.parent.mkdir(mode=0o700)
    path.write_text(json.dumps({"allow_model_downloads": True}), encoding="utf-8")
    os.chmod(path, 0o600)
    with pytest.raises(RuntimeError, match="invalid; refusing"):
        PlatformSettingsStore(path).read()


def test_joint_vision_timeout_is_configurable_and_bounded(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "private",
        joint_vision_inference_timeout_seconds=300,
    )
    assert settings.joint_vision_inference_timeout_seconds == 300
    with pytest.raises(ValidationError, match="JOINT_VISION_INFERENCE_TIMEOUT_SECONDS"):
        Settings(data_dir=tmp_path / "private", joint_vision_inference_timeout_seconds=601)


def test_app_passes_joint_vision_timeout_to_ollama_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def provider_factory(*args: object, **kwargs: object) -> FakeProvider:
        captured.update(kwargs)
        provider = FakeProvider()
        provider.model = "qwen2.5:3b"
        return provider

    monkeypatch.setattr(api_main, "OllamaProvider", provider_factory)
    create_app(
        Settings(data_dir=tmp_path / "private", joint_vision_inference_timeout_seconds=270),
        api_token=TEST_TOKEN,
    )

    assert captured["joint_vision_timeout_seconds"] == 270


def test_symlink_settings_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "private" / "platform-settings.json"
    path.parent.mkdir(mode=0o700)
    secret = tmp_path / "secret.json"
    secret.write_text(PlatformSettings().model_dump_json(), encoding="utf-8")
    path.symlink_to(secret)
    with pytest.raises((RuntimeError, OSError)):
        PlatformSettingsStore(path).read()


def test_platform_status_and_model_inventory_are_independently_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_main, "network_manager_status", _connected)
    settings = Settings(data_dir=tmp_path / "private")
    app = create_app(settings, PlatformProvider(), api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        inventory = client.get("/api/platform/models")
        status = client.get("/api/platform/status")
    assert inventory.status_code == 200
    assert inventory.json()["runtime"] in {"available", "unavailable"}
    assert inventory.json()["downloads_available"] is False
    models = {item["model_id"]: item for item in inventory.json()["models"]}
    assert set(models) == {
        "qwen2.5:3b",
        "qwen2.5-coder:7b",
        "qwen3-vl:2b-instruct-q4_K_M",
        EMBEDDING_MODEL_ID,
        "unregistered:model",
    }
    embedding_model = models[EMBEDDING_MODEL_ID]
    assert embedding_model["approved"] is True
    assert embedding_model["installed"] is True
    assert embedding_model["capabilities"] == [EMBEDDING_CAPABILITY]
    assert (
        next(
            item for item in inventory.json()["models"] if item["model_id"] == "unregistered:model"
        )["approved"]
        is False
    )
    assert status.status_code == 200
    body = status.json()
    assert body["backend"]["state"] == "connected"
    assert body["internet_permission"]["state"] == "denied"
    assert body["internet_connectivity"]["state"] == "available"
    assert body["internet_connectivity"]["source"] == (
        "NetworkManager host connectivity classification"
    )
    assert body["egress_enforcement"] == "application_guarded"
    assert body["network_connection"] == {
        "state": "connected_ethernet",
        "source": "NetworkManager device type and link state",
    }


def test_embedding_verification_uses_registered_embedding_capability_and_live_provider(
    tmp_path: Path,
) -> None:
    provider = PlatformProvider()
    app = create_app(Settings(data_dir=tmp_path / "private"), provider, api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        response = client.post(
            "/api/platform/models/verify", json={"model_id": EMBEDDING_MODEL_ID}
        )

    assert response.status_code == 200
    assert response.json() == {
        "model_id": EMBEDDING_MODEL_ID,
        "capability": EMBEDDING_CAPABILITY,
        "status": "verified",
        "dimensions": 3,
    }
    assert provider.embedding_call == (
        ["SovereignAI local embedding verification"],
        EMBEDDING_MODEL_ID,
    )


def test_embedding_verification_rejects_unregistered_or_uninstalled_models(
    tmp_path: Path,
) -> None:
    provider = PlatformProvider()
    app = create_app(Settings(data_dir=tmp_path / "private"), provider, api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        generation_model = client.post(
            "/api/platform/models/verify", json={"model_id": "qwen2.5:3b"}
        )
        provider.installed.remove(EMBEDDING_MODEL_ID)
        unavailable = client.post(
            "/api/platform/models/verify", json={"model_id": EMBEDDING_MODEL_ID}
        )

    assert generation_model.status_code == 422
    assert generation_model.json()["error"]["code"] == "model_verification_unsupported"
    assert unavailable.status_code == 409
    assert unavailable.json()["error"]["code"] == "model_not_installed"
    assert provider.embedding_call is None


async def _connected() -> NetworkStatus:
    return NetworkStatus("connected_ethernet", "available")


def test_connectivity_endpoint_reports_independent_network_and_internet_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def network_status() -> NetworkStatus:
        return NetworkStatus("connected_wifi", "no_internet")

    monkeypatch.setattr(api_main, "network_manager_status", network_status)
    app = create_app(
        Settings(data_dir=tmp_path / "private"), PlatformProvider(), api_token=TEST_TOKEN
    )
    with SyncASGITestClient(app) as client:
        response = client.get("/api/platform/connectivity")
    assert response.status_code == 200
    assert response.json() == {
        "network_connection": "connected_wifi",
        "network_connection_source": "NetworkManager device type and link state",
        "internet_connectivity": "no_internet",
        "internet_connectivity_source": "NetworkManager host connectivity classification",
    }


def test_connectivity_endpoint_preserves_unknown_when_networkmanager_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def network_status() -> NetworkStatus:
        return NetworkStatus("unknown", "unknown")

    monkeypatch.setattr(api_main, "network_manager_status", network_status)
    app = create_app(
        Settings(data_dir=tmp_path / "private"), PlatformProvider(), api_token=TEST_TOKEN
    )
    with SyncASGITestClient(app) as client:
        response = client.get("/api/platform/connectivity")
    assert response.status_code == 200
    assert response.json()["network_connection"] == "unknown"
    assert response.json()["internet_connectivity"] == "unknown"


def test_network_permission_enable_is_persisted_and_audited(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "private")
    app = create_app(settings, PlatformProvider(), api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        response = client.request(
            "PUT",
            "/api/platform/network-permissions",
            json={
                "allow_internet": True,
                "allow_model_downloads": False,
                "allow_python_package_install": False,
            },
        )
        status = client.get("/api/platform/status")
    assert response.status_code == 200
    assert response.json()["permissions"]["allow_internet"] is True
    assert response.json()["enforcement"] == "application_guarded"
    assert status.json()["network_permissions"]["allow_internet"] is True
    assert status.json()["egress_enforcement"] == "application_guarded"
    assert status.json()["internet_permission"]["state"] == "allowed"
    events = [
        json.loads(line)
        for line in (settings.data_dir / "audit" / "events.jsonl").read_text().splitlines()
    ]
    assert any(
        event["action"] == "platform.configure" and event["outcome"] == "allowed"
        for event in events
    )
    assert any(
        event["action"] == "platform.network-permission" and event["outcome"] == "allowed"
        for event in events
    )
    assert PlatformSettingsStore(settings.data_dir / "platform-settings.json").read().allow_internet


def test_pipeline_default_is_persisted_only_after_capability_install_and_budget_checks(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path / "private")
    app = create_app(settings, PlatformProvider(), api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        invalid_capability = client.request(
            "PUT",
            "/api/platform/model-default",
            json={"pipeline": "vision", "model_id": "qwen2.5:3b"},
        )
        saved = client.request(
            "PUT",
            "/api/platform/model-default",
            json={"pipeline": "reasoning", "model_id": "qwen2.5:3b"},
        )
    assert invalid_capability.status_code == 422
    assert saved.status_code == 200
    persisted = PlatformSettingsStore(settings.data_dir / "platform-settings.json").read()
    assert persisted.default_models["reasoning"] == "qwen2.5:3b"


def test_pipeline_model_selection_rejects_when_gpu_and_safe_cpu_budget_are_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unavailable_gpu_low_ram():
        return HostResources(
            ram_total_mib=16384,
            ram_available_mib=1024,
            ram_status="available",
        )

    monkeypatch.setattr(api_main, "detect_host_resources", unavailable_gpu_low_ram)
    settings = Settings(data_dir=tmp_path / "private")
    app = create_app(settings, PlatformProvider(), api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        response = client.request(
            "PUT",
            "/api/platform/model-default",
            json={"pipeline": "vision", "model_id": "qwen3-vl:2b-instruct-q4_K_M"},
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "model_resource_limit"


def test_model_removal_requires_one_use_human_approval_and_cannot_remove_a_default(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path / "private")
    provider = PlatformProvider()
    app = create_app(settings, provider, api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        default_attempt = client.post(
            "/api/platform/model-removal-approval", json={"model_id": "qwen2.5:3b"}
        )
        request_approval = client.post(
            "/api/platform/model-removal-approval", json={"model_id": "unregistered:model"}
        )
        approval_id = request_approval.json()["approval_id"]
        approved = client.post(f"/api/approvals/{approval_id}/approve")
        removed = client.request(
            "POST",
            "/api/platform/models/remove",
            json={"model_id": "unregistered:model"},
            headers={"X-Approval-ID": approval_id},
        )
        repeated = client.request(
            "POST",
            "/api/platform/models/remove",
            json={"model_id": "unregistered:model"},
            headers={"X-Approval-ID": approval_id},
        )
    assert default_attempt.status_code == 409
    assert request_approval.status_code == 200
    assert approved.status_code == 204
    assert removed.status_code == 204
    assert repeated.status_code == 403
    assert provider.deleted == ["unregistered:model"]
    events = [
        json.loads(line)
        for line in (settings.data_dir / "audit" / "events.jsonl").read_text().splitlines()
    ]
    assert any(
        event["action"] == "model.remove" and event["outcome"] == "completed" for event in events
    )
