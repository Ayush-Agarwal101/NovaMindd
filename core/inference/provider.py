"""Local inference provider contract and Ollama HTTP adapter."""

from __future__ import annotations

import base64
import ipaddress
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable, Protocol
from urllib.parse import urlsplit

import httpx


class ProviderError(Exception):
    """A local inference provider could not return a valid response."""

    def __init__(
        self, code: str, message: str, *, diagnostics: dict[str, int] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.diagnostics = diagnostics


@dataclass(frozen=True, slots=True)
class InferenceMetrics:
    wall_seconds: float
    total_seconds: float | None = None
    load_seconds: float | None = None
    prompt_tokens: int | None = None
    prompt_seconds: float | None = None
    generated_tokens: int | None = None
    generation_seconds: float | None = None
    done: bool | None = None
    done_reason: str | None = None
    response_chars: int | None = None

    @property
    def tokens_per_second(self) -> float | None:
        if not self.generated_tokens or not self.generation_seconds:
            return None
        return self.generated_tokens / self.generation_seconds


class ModelProvider(Protocol):
    async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
        """Generate structured response text from a bounded prompt."""


class OllamaProvider:
    """Ollama adapter with local inference always allowed and remote HTTPS policy guarded."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
        coding_timeout_seconds: float | None = None,
        joint_vision_timeout_seconds: float = 240.0,
        internet_access_allowed: Callable[[], bool] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.coding_timeout_seconds = (
            timeout_seconds if coding_timeout_seconds is None else coding_timeout_seconds
        )
        self.joint_vision_timeout_seconds = joint_vision_timeout_seconds
        self.transport = transport
        self.internet_access_allowed = internet_access_allowed or (lambda: False)
        parsed = urlsplit(self.base_url)
        try:
            address = ipaddress.ip_address(parsed.hostname or "")
            is_loopback = address.is_loopback
        except ValueError:
            is_loopback = False
        if (
            parsed.scheme not in {"http", "https"}
            or (is_loopback and parsed.scheme != "http")
            or (not is_loopback and parsed.scheme != "https")
            or parsed.username
            or parsed.password
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Ollama endpoint must be a credential-free local HTTP or remote HTTPS origin")
        self._requires_internet = not is_loopback
        if not model or len(model) > 128 or any(ord(char) < 32 for char in model):
            raise ValueError("Ollama model identifier is invalid")
        if not 1 <= timeout_seconds <= 600:
            raise ValueError("Inference timeout must be between 1 and 600 seconds")
        if not 1 <= self.coding_timeout_seconds <= 600:
            raise ValueError("Coding inference timeout must be between 1 and 600 seconds")
        if not 1 <= self.joint_vision_timeout_seconds <= 600:
            raise ValueError("Joint Vision inference timeout must be between 1 and 600 seconds")
        self.last_metrics: InferenceMetrics | None = None

    async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
        return await self.generate_for_model(self.model, prompt, response_schema)

    async def embed(
        self, inputs: Sequence[str], model: str
    ) -> list[list[float]]:
        """Create bounded local Ollama embeddings without involving generation routing."""
        if not 1 <= len(inputs) <= 32 or any(
            not isinstance(item, str) or not item or len(item) > 8192 for item in inputs
        ):
            raise ProviderError("embedding_input_invalid", "The local embedding input is invalid.")
        self._enforce_network_policy()
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout_seconds),
                trust_env=False,
                follow_redirects=False,
                transport=self.transport,
            ) as client:
                response = await client.post(
                    "/api/embed",
                    json={"model": model, "input": list(inputs), "keep_alive": "30s"},
                )
                if response.status_code == 404:
                    raise ProviderError(
                        "embedding_model_unavailable",
                        "The configured local embedding model is unavailable.",
                    )
                response.raise_for_status()
                payload = response.json()
                vectors = payload.get("embeddings") if isinstance(payload, dict) else None
                if (
                    not isinstance(vectors, list)
                    or len(vectors) != len(inputs)
                    or any(not isinstance(vector, list) for vector in vectors)
                ):
                    raise ProviderError(
                        "embedding_response_invalid",
                        "The local embedding model returned invalid vectors.",
                    )
                return vectors
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderError("embedding_timeout", "Local embedding exceeded its time limit.") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                "embedding_failed", "The local embedding request failed."
            ) from exc
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            raise ProviderError(
                "embedding_response_invalid", "The local embedding response was invalid."
            ) from exc

    async def generate_for_model(
        self, model: str, prompt: str, response_schema: dict[str, object]
    ) -> str:
        return await self._generate(model, prompt, response_schema)

    async def generate_for_model_with_timeout(
        self,
        model: str,
        prompt: str,
        response_schema: dict[str, object],
        *,
        timeout_seconds: float,
    ) -> str:
        return await self._generate(
            model, prompt, response_schema, timeout_seconds=timeout_seconds
        )

    async def generate_vision_for_model(
        self,
        model: str,
        prompt: str,
        response_schema: dict[str, object],
        image_bytes: bytes | Sequence[bytes],
        *,
        num_ctx: int | None = None,
    ) -> str:
        images = (image_bytes,) if isinstance(image_bytes, bytes) else tuple(image_bytes)
        if not 1 <= len(images) <= 4 or any(
            not item or len(item) > 6 * 1024 * 1024 for item in images
        ):
            raise ProviderError("image_input_invalid", "The normalized image exceeds its limit.")
        return await self._generate(
            model,
            prompt,
            response_schema,
            images=[base64.b64encode(item).decode("ascii") for item in images],
            read_timeout_seconds=(
                self.joint_vision_timeout_seconds if len(images) > 1 else None
            ),
            num_ctx=(
                num_ctx
                if num_ctx is not None
                else 8192 if model == "qwen3-vl:2b-instruct-q4_K_M" else None
            ),
            num_predict=4096 if len(images) > 1 else None,
        )

    async def _generate(
        self,
        model: str,
        prompt: str,
        response_schema: dict[str, object],
        *,
        images: list[str] | None = None,
        timeout_seconds: float | None = None,
        read_timeout_seconds: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> str:
        started = time.perf_counter()
        self.last_metrics = None
        message: dict[str, object] = {"role": "user", "content": prompt}
        if images is not None:
            message["images"] = images
        timeout = httpx.Timeout(timeout_seconds or self.timeout_seconds)
        if read_timeout_seconds is not None:
            timeout = httpx.Timeout(
                timeout_seconds or self.timeout_seconds,
                read=read_timeout_seconds,
            )
        try:
            self._enforce_network_policy()
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=timeout,
                trust_env=False,
                follow_redirects=False,
                transport=self.transport,
            ) as client:
                options: dict[str, int | float] = {"temperature": 0}
                if num_ctx is not None:
                    options["num_ctx"] = num_ctx
                if num_predict is not None:
                    options["num_predict"] = num_predict
                response = await client.post(
                    "/api/chat",
                    json={
                        "model": model,
                        "messages": [message],
                        "stream": False,
                        "format": response_schema,
                        "options": options,
                    },
                )
                if response.status_code == 404:
                    raise ProviderError(
                        "model_unavailable", "The configured local model is unavailable."
                    )
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ProviderError(
                        "invalid_response", "The local model returned an invalid response."
                    )
                content = payload.get("message", {}).get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ProviderError(
                        "invalid_response", "The local model returned an empty response."
                    )
                self.last_metrics = _metrics(
                    payload, time.perf_counter() - started, response_chars=len(content)
                )
                return content
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderError(
                "inference_timeout",
                "Local inference exceeded its time limit.",
                diagnostics={
                    "elapsed_ms": max(0, round((time.perf_counter() - started) * 1000))
                },
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderError("inference_failed", "The local inference request failed.") from exc
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            raise ProviderError(
                "invalid_response", "The local model returned an invalid response."
            ) from exc

    async def list_installed_models(self) -> set[str]:
        payload = await self._get_json("/api/tags")
        models = payload.get("models")
        if not isinstance(models, list):
            raise ProviderError("invalid_response", "Ollama returned an invalid model list.")
        return {
            name
            for item in models
            if isinstance(item, dict) and isinstance((name := item.get("name")), str) and name
        }

    async def list_resident_models(self) -> dict[str, int]:
        runtime_models = await self.list_runtime_models()
        # Keep residency discovery useful when Ollama omits size_vram for CPU models.
        # Callers that need resident IDs plus unknown values use list_runtime_models.
        return {
            model_id: vram for model_id, vram in runtime_models.items() if vram is not None
        }

    async def list_runtime_models(self) -> dict[str, int | None]:
        """Return `/api/ps` residency and only VRAM values explicitly reported by Ollama."""
        payload = await self._get_json("/api/ps")
        models = payload.get("models")
        if not isinstance(models, list):
            raise ProviderError("invalid_response", "Ollama returned an invalid residency list.")
        resident: dict[str, int | None] = {}
        for item in models:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise ProviderError("invalid_response", "Ollama returned invalid residency data.")
            name = item["name"]
            vram_bytes = item.get("size_vram")
            if vram_bytes is None:
                vram_mib = None
            elif (
                isinstance(vram_bytes, int) and not isinstance(vram_bytes, bool) and vram_bytes >= 0
            ):
                vram_mib = vram_bytes // (1024 * 1024)
            else:
                raise ProviderError("invalid_response", "Ollama returned invalid VRAM metadata.")
            resident[name] = vram_mib
        return resident

    async def load_model(self, model: str, keep_alive: str = "5m") -> None:
        await self._post_json(
            "/api/generate",
            {"model": model, "prompt": "", "stream": False, "keep_alive": keep_alive},
        )

    async def unload_model(self, model: str) -> None:
        await self._post_json(
            "/api/generate",
            {"model": model, "prompt": "", "stream": False, "keep_alive": 0},
        )

    async def delete_model(self, model: str) -> None:
        """Remove an installed model through the configured loopback Ollama API."""
        try:
            self._enforce_network_policy()
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout_seconds),
                trust_env=False,
                follow_redirects=False,
                transport=self.transport,
            ) as client:
                response = await client.request("DELETE", "/api/delete", json={"model": model})
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ProviderError(
                "model_operation_timeout", "Ollama model removal timed out."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError("model_removal_failed", "Ollama model removal failed.") from exc

    async def _get_json(self, path: str) -> dict[str, object]:
        try:
            self._enforce_network_policy()
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout_seconds),
                trust_env=False,
                follow_redirects=False,
                transport=self.transport,
            ) as client:
                response = await client.get(path)
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ProviderError("invalid_response", "Ollama returned invalid metadata.")
                return payload
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderError("inference_timeout", "Ollama metadata request timed out.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError("inference_failed", "Ollama metadata request failed.") from exc

    async def _post_json(self, path: str, body: dict[str, object]) -> dict[str, object]:
        try:
            self._enforce_network_policy()
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout_seconds),
                trust_env=False,
                follow_redirects=False,
                transport=self.transport,
            ) as client:
                response = await client.post(path, json=body)
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ProviderError("invalid_response", "Ollama returned invalid metadata.")
                return payload
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderError("inference_timeout", "Ollama model operation timed out.") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderError("inference_failed", "Ollama model operation failed.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(
                "invalid_response", "Ollama returned an invalid model operation response."
            ) from exc

    def _enforce_network_policy(self) -> None:
        if self._requires_internet and not self.internet_access_allowed():
            raise ProviderError(
                "network_access_disabled",
                "External inference is blocked by the current Internet access setting.",
            )


def _metrics(
    payload: dict[str, object], wall_seconds: float, *, response_chars: int | None = None
) -> InferenceMetrics:
    def seconds(name: str) -> float | None:
        value = payload.get(name)
        return value / 1_000_000_000 if isinstance(value, int) and value >= 0 else None

    def count(name: str) -> int | None:
        value = payload.get(name)
        return (
            value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
        )

    done = payload.get("done")
    done_reason = payload.get("done_reason")
    if not isinstance(done_reason, str) or done_reason not in {"stop", "length", "load"}:
        done_reason = None

    return InferenceMetrics(
        wall_seconds=wall_seconds,
        total_seconds=seconds("total_duration"),
        load_seconds=seconds("load_duration"),
        prompt_tokens=count("prompt_eval_count"),
        prompt_seconds=seconds("prompt_eval_duration"),
        generated_tokens=count("eval_count"),
        generation_seconds=seconds("eval_duration"),
        done=done if isinstance(done, bool) else None,
        done_reason=done_reason,
        response_chars=response_chars,
    )
