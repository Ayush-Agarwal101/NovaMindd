from __future__ import annotations

import asyncio
import json

import httpx

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from core.inference.provider import OllamaProvider
from core.inference.routing import (
    ModelRouter,
    clear_runtime_workflow_stage,
    inference_trace_scope,
    runtime_activity_snapshot,
    set_runtime_workflow_stage,
)
from tests.helpers import TEST_TOKEN, SyncASGITestClient


class RuntimeProvider:
    async def list_runtime_models(self):
        return {"qwen2.5:3b": 2048, "cpu-only-model": None}


def test_runtime_endpoint_reports_observed_residency_and_only_reported_vram(tmp_path) -> None:
    app = create_app(
        Settings(data_dir=tmp_path / "private"), RuntimeProvider(), api_token=TEST_TOKEN
    )
    with SyncASGITestClient(app) as client:
        response = client.get("/api/platform/runtime")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "available"
    assert {model["model_id"]: model["vram_mib"] for model in body["models"]} == {
        "qwen2.5:3b": 2048,
        "cpu-only-model": None,
    }
    assert body["observed_at"]


def test_runtime_endpoint_reports_unavailable_without_fabricating_models(tmp_path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "private"), object(), api_token=TEST_TOKEN)
    with SyncASGITestClient(app) as client:
        response = client.get("/api/platform/runtime")
    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert response.json()["models"] == []


def test_runtime_endpoint_reports_unavailable_when_ollama_api_fails(tmp_path) -> None:
    local = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen2.5:3b",
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(503, json={"error": "unavailable"})
        ),
    )
    app = create_app(
        Settings(data_dir=tmp_path / "private"),
        ModelRouter(local),
        api_token=TEST_TOKEN,
    )
    with SyncASGITestClient(app) as client:
        response = client.get("/api/platform/runtime")
    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert response.json()["models"] == []


def test_ollama_runtime_snapshot_keeps_unknown_vram_unknown() -> None:
    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "qwen2.5:3b", "size_vram": 2 * 1024 * 1024 * 1024},
                    {"name": "cpu-model"},
                ]
            },
        )

    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen2.5:3b",
        transport=httpx.MockTransport(respond),
    )
    assert asyncio.run(provider.list_runtime_models()) == {
        "qwen2.5:3b": 2048,
        "cpu-model": None,
    }


def test_monitor_tracks_actual_active_and_last_router_inference() -> None:
    async def run() -> None:
        started = asyncio.Event()
        finish = asyncio.Event()

        class BlockingProvider:
            model = "unused"

            async def list_installed_models(self):
                return {"qwen2.5:3b"}

            async def list_resident_models(self):
                return {}

            async def generate_for_model(self, model, prompt, response_schema):
                started.set()
                await finish.wait()
                return json.dumps({"result": "ok"})

        router = ModelRouter(BlockingProvider())
        with inference_trace_scope("reasoning", "live-request"):
            task = asyncio.create_task(router.generate_reasoning("task", {"type": "object"}))
            await started.wait()
            active = runtime_activity_snapshot()["active_inferences"]
            assert active[0]["model_id"] == "qwen2.5:3b"
            assert active[0]["pipeline"] == "reasoning"
            finish.set()
            await task

        snapshot = runtime_activity_snapshot()
        assert snapshot["active_inferences"] == []
        assert snapshot["last_inference"]["used_for_inference"] is True
        assert snapshot["last_inference"]["status"] == "completed"
        assert snapshot["last_inference"]["request_id"] == "live-request"

    asyncio.run(run())


def test_runtime_monitor_workflow_stage_is_explicitly_cleared() -> None:
    set_runtime_workflow_stage("workflow-request", "vision-1", "vision")
    try:
        snapshot = runtime_activity_snapshot()
        assert snapshot["workflow_stages"][-1]["stage_id"] == "vision-1"
    finally:
        clear_runtime_workflow_stage("workflow-request")
    assert all(
        stage["request_id"] != "workflow-request"
        for stage in runtime_activity_snapshot()["workflow_stages"]
    )
