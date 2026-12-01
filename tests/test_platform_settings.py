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
from core.inference.routing import ModelRegistry
from tests.helpers import TEST_TOKEN, FakeProvider, SyncASGITestClient


class PlatformProvider(FakeProvider):
    model = "qwen2.5:3b"
    registry = ModelRegistry()

    def __init__(self) -> None:
        super().__init__()
        self.installed = {"qwen2.5:3b", "qwen3-vl:2b-instruct-q4_K_M", "unregistered:model"}
        self.deleted: list[str] = []

    async def list_installed_models(self) -> set[str]:
        return self.installed

    async def list_resident_models(self) -> dict[str, int]:
        return {}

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


@pytest.mark.parametrize(
    "permission",
    ["allow_internet", "allow_model_downloads", "allow_python_package_install"],
)
def test_outbound_permissions_cannot_be_enabled_without_enforcement(permission: str) -> None:
    with pytest.raises(ValidationError, match="cannot be enabled"):
        PlatformSettings(**{permission: True})


def test_invalid_persisted_settings_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "private" / "platform-settings.json"
    path.parent.mkdir(mode=0o700)
    path.write_text(json.dumps({"allow_internet": True}), encoding="utf-8")
    os.chmod(path, 0o600)
    with pytest.raises(RuntimeError, match="invalid; refusing"):
        PlatformSettingsStore(path).read()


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
    assert {item["model_id"] for item in inventory.json()["models"]} == {
        "qwen2.5:3b",
        "qwen2.5-coder:7b",
        "qwen3-vl:2b-instruct-q4_K_M",
        "unregistered:model",
    }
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
    assert body["egress_enforcement"] == "unavailable"
    assert body["network_connection"] == {
        "state": "connected_ethernet",
        "source": "NetworkManager device type and link state",
    }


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


def test_network_permission_enable_fails_closed_and_is_audited(tmp_path: Path) -> None:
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
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "egress_enforcement_unavailable"
    events = [
        json.loads(line)
        for line in (settings.data_dir / "audit" / "events.jsonl").read_text().splitlines()
    ]
    assert any(
        event["action"] == "platform.configure" and event["outcome"] == "allowed"
        for event in events
    )
    assert any(
        event["action"] == "platform.network-permission" and event["outcome"] == "denied"
        for event in events
    )
    assert not (settings.data_dir / "platform-settings.json").exists()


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


def test_pipeline_model_selection_rejects_resource_estimate_over_budget(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "private", model_vram_budget_mib=1000)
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
