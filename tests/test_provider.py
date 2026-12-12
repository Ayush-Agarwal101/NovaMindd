from __future__ import annotations

import asyncio
import base64

import httpx
import pytest
from pydantic import ValidationError

from apps.api.sovereign_api.config import Settings
from core.inference.provider import OllamaProvider, ProviderError


def test_configuration_rejects_non_loopback_inference_endpoints(tmp_path) -> None:
    remote = Settings(data_dir=tmp_path / "remote", ollama_base_url="https://example.com:11434")
    assert remote.ollama_base_url == "https://example.com:11434"
    with pytest.raises(ValidationError):
        Settings(data_dir=tmp_path / "data", ollama_base_url="http://example.com:11434")
    with pytest.raises(ValidationError):
        Settings(data_dir=tmp_path / "data", ollama_base_url="https://127.0.0.1:11434")
    with pytest.raises(ValidationError):
        Settings(data_dir=tmp_path / "data", ollama_base_url="http://localhost:11434")


def test_ollama_adapter_uses_local_chat_endpoint_and_json_schema() -> None:
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{"claims": []}'},
                "done": True,
                "done_reason": "stop",
                "total_duration": 2_000_000_000,
                "load_duration": 500_000_000,
                "prompt_eval_count": 100,
                "prompt_eval_duration": 500_000_000,
                "eval_count": 20,
                "eval_duration": 1_000_000_000,
            },
        )

    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "local-test-model",
        transport=httpx.MockTransport(respond),
    )
    result = asyncio.run(provider.generate("question and evidence", {"type": "object"}))

    assert result == '{"claims": []}'
    assert len(calls) == 1
    assert calls[0].url.path == "/api/chat"
    payload = __import__("json").loads(calls[0].content)
    assert payload["model"] == "local-test-model"
    assert payload["stream"] is False
    assert payload["format"] == {"type": "object"}
    assert payload["options"] == {"temperature": 0}
    assert provider.last_metrics is not None
    assert provider.last_metrics.done is True
    assert provider.last_metrics.done_reason == "stop"
    assert provider.last_metrics.generated_tokens == 20
    assert provider.last_metrics.prompt_tokens == 100
    assert provider.last_metrics.response_chars == len(result)
    assert provider.last_metrics.tokens_per_second == 20
    assert provider.last_metrics.load_seconds == 0.5


def test_ollama_embedding_adapter_posts_local_batch_and_returns_vectors() -> None:
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen2.5:3b",
        transport=httpx.MockTransport(respond),
    )
    vectors = asyncio.run(
        provider.embed(["chunk one", "chunk two"], model="qwen3-embedding:0.6b")
    )

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert calls[0].url.path == "/api/embed"
    payload = __import__("json").loads(calls[0].content)
    assert payload["model"] == "qwen3-embedding:0.6b"
    assert payload["input"] == ["chunk one", "chunk two"]
    assert payload["keep_alive"] == "30s"


def test_coding_inference_uses_its_extended_bounded_timeout() -> None:
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"message": {"content": '{"content":"print(1)"}'}})

    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "coding-model",
        timeout_seconds=120,
        coding_timeout_seconds=240,
        transport=httpx.MockTransport(respond),
    )
    asyncio.run(
        provider.generate_for_model_with_timeout(
            "coding-model", "generate source", {"type": "object"}, timeout_seconds=240
        )
    )

    assert calls[0].extensions["timeout"]["read"] == 240


def test_ollama_vision_adapter_posts_normalized_image_as_local_base64() -> None:
    calls: list[httpx.Request] = []
    image = b"\x89PNG\r\n\x1a\nvalidated-image"

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"message": {"content": '{"description":"A valve"}'}})

    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen3-vl:2b-instruct-q4_K_M",
        transport=httpx.MockTransport(respond),
    )
    result = asyncio.run(
        provider.generate_vision_for_model(
            "qwen3-vl:2b-instruct-q4_K_M", "Describe image", {"type": "object"}, image
        )
    )
    assert result == '{"description":"A valve"}'
    payload = __import__("json").loads(calls[0].content)
    assert calls[0].url.host == "127.0.0.1"
    assert payload["messages"][0]["images"] == [base64.b64encode(image).decode("ascii")]
    assert payload["model"] == "qwen3-vl:2b-instruct-q4_K_M"
    assert payload["options"] == {"temperature": 0, "num_ctx": 8192}
    assert calls[0].extensions["timeout"]["read"] == 120
    assert calls[0].extensions["timeout"]["connect"] == 120
    assert "images" not in payload["messages"][0].get("content", "")


def test_ollama_vision_adapter_posts_all_images_in_one_chat_message() -> None:
    calls: list[httpx.Request] = []
    images = (b"first-normalized-png", b"second-normalized-png")

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "message": {"content": "{}"},
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 6452,
                "eval_count": 1740,
            },
        )

    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen3-vl:2b-instruct-q4_K_M",
        transport=httpx.MockTransport(respond),
    )
    asyncio.run(provider.generate_vision_for_model(
        "qwen3-vl:2b-instruct-q4_K_M", "Compare both images", {"type": "object"}, images
    ))
    payload = __import__("json").loads(calls[0].content)
    assert len(calls) == 1
    assert payload["messages"][0]["content"] == "Compare both images"
    assert payload["messages"][0]["images"] == [
        base64.b64encode(image).decode("ascii") for image in images
    ]
    assert payload["format"] == {"type": "object"}
    assert payload["options"] == {
        "temperature": 0,
        "num_ctx": 8192,
        "num_predict": 4096,
    }
    assert calls[0].extensions["timeout"]["read"] == 240
    assert calls[0].extensions["timeout"]["connect"] == 120
    assert provider.last_metrics is not None
    assert provider.last_metrics.done_reason == "length"
    assert provider.last_metrics.prompt_tokens == 6452
    assert provider.last_metrics.generated_tokens == 1740


def test_joint_vision_adapter_uses_selected_safe_context_without_raising_output_cap() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"message": {"content": "{}"}, "done": True, "done_reason": "stop"},
        )

    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen3-vl:2b-instruct-q4_K_M",
        transport=httpx.MockTransport(respond),
    )
    asyncio.run(provider.generate_vision_for_model(
        "qwen3-vl:2b-instruct-q4_K_M",
        "concise question",
        {"type": "object"},
        (b"one", b"two"),
        num_ctx=12288,
    ))

    payload = __import__("json").loads(requests[0].content)
    assert payload["options"] == {
        "temperature": 0,
        "num_ctx": 12288,
        "num_predict": 4096,
    }


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434",
        "http://example.com:11434",
        "http://127.0.0.1:11434/api",
        "http://user@127.0.0.1:11434",
    ],
)
def test_provider_constructor_independently_rejects_non_loopback_or_non_origin_url(
    url: str,
) -> None:
    with pytest.raises(ValueError):
        OllamaProvider(url, "qwen2.5:3b")


def test_remote_provider_is_blocked_until_live_permission_is_enabled() -> None:
    requests: list[httpx.Request] = []
    allowed = False

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"message": {"content": '{"ok":true}'}, "done": True},
        )

    provider = OllamaProvider(
        "https://models.example.test",
        "model",
        transport=httpx.MockTransport(respond),
        internet_access_allowed=lambda: allowed,
    )
    with pytest.raises(ProviderError) as blocked:
        asyncio.run(provider.generate("prompt", {"type": "object"}))
    assert blocked.value.code == "network_access_disabled"
    assert requests == []

    allowed = True
    assert asyncio.run(provider.generate("prompt", {"type": "object"})) == '{"ok":true}'
    assert len(requests) == 1
    assert requests[0].url.scheme == "https"


def test_loopback_provider_ignores_internet_permission() -> None:
    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "model",
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                json={"message": {"content": '{"ok":true}'}, "done": True},
            )
        ),
        internet_access_allowed=lambda: False,
    )
    assert asyncio.run(provider.generate("prompt", {"type": "object"})) == '{"ok":true}'


def test_ollama_adapter_does_not_follow_redirects_or_hide_provider_failures() -> None:
    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "model",
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(307, headers={"location": "http://example.com"})
        ),
    )
    with pytest.raises(ProviderError):
        asyncio.run(provider.generate("prompt", {"type": "object"}))


def test_ollama_provider_classifies_missing_model_without_fallback() -> None:
    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen2.5:3b",
        transport=httpx.MockTransport(lambda _request: httpx.Response(404)),
    )
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(provider.generate("prompt", {"type": "object"}))
    assert exc_info.value.code == "model_unavailable"
    assert provider.last_metrics is None


def test_ollama_timeout_is_typed_and_never_retries_another_provider() -> None:
    calls = 0

    def timeout(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("test timeout")

    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen2.5:3b",
        transport=httpx.MockTransport(timeout),
    )
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(provider.generate("prompt", {"type": "object"}))
    assert exc_info.value.code == "inference_timeout"
    assert exc_info.value.diagnostics is not None
    assert exc_info.value.diagnostics["elapsed_ms"] >= 0
    assert calls == 1
    assert provider.last_metrics is None


def test_ollama_model_inventory_and_residency_controls_use_local_management_endpoints() -> None:
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})
        if request.url.path == "/api/ps":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5:3b", "size_vram": 2 * 1024 * 1024 * 1024}]},
            )
        return httpx.Response(200, json={"done": True})

    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen2.5:3b",
        transport=httpx.MockTransport(respond),
    )
    assert asyncio.run(provider.list_installed_models()) == {"qwen2.5:3b"}
    assert asyncio.run(provider.list_resident_models()) == {"qwen2.5:3b": 2048}
    asyncio.run(provider.load_model("qwen2.5:3b"))
    asyncio.run(provider.unload_model("qwen2.5:3b"))

    assert [request.url.path for request in calls] == [
        "/api/tags",
        "/api/ps",
        "/api/generate",
        "/api/generate",
    ]
    load_body = __import__("json").loads(calls[2].content)
    unload_body = __import__("json").loads(calls[3].content)
    assert load_body["keep_alive"] == "5m"
    assert unload_body["keep_alive"] == 0


def test_ollama_model_removal_uses_documented_delete_endpoint_and_model_field() -> None:
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={})

    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen2.5:3b",
        transport=httpx.MockTransport(respond),
    )
    asyncio.run(provider.delete_model("qwen2.5:3b"))
    assert calls[0].method == "DELETE"
    assert calls[0].url.path == "/api/delete"
    assert __import__("json").loads(calls[0].content) == {"model": "qwen2.5:3b"}


def test_ollama_residency_keeps_unknown_vram_distinct_from_zero() -> None:
    provider = OllamaProvider(
        "http://127.0.0.1:11434",
        "qwen2.5:3b",
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "cpu-resident"},
                        {"name": "zero-vram-resident", "size_vram": 0},
                    ]
                },
            )
        ),
    )

    assert asyncio.run(provider.list_runtime_models()) == {
        "cpu-resident": None,
        "zero-vram-resident": 0,
    }
    assert asyncio.run(provider.list_resident_models()) == {"zero-vram-resident": 0}
