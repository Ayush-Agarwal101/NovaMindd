"""Validated application settings."""

from __future__ import annotations

import ipaddress
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings loaded only from explicit environment variables and defaults."""

    model_config = SettingsConfigDict(env_prefix="SOVEREIGN_", extra="ignore")

    data_dir: Path = Path.home() / ".local" / "share" / "sovereignai"
    frontend_origin: str = "http://127.0.0.1:5173"
    max_upload_bytes: int = 25 * 1024 * 1024
    max_request_bytes: int = 26 * 1024 * 1024
    max_pdf_pages: int = 500
    max_storage_bytes: int = 2 * 1024 * 1024 * 1024
    max_documents: int = 500
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    inference_timeout_seconds: float = 120.0
    joint_vision_inference_timeout_seconds: float = 240.0
    coding_inference_timeout_seconds: float = 240.0
    retrieval_reranking_enabled: bool = True
    retrieval_candidate_limit: int = 16

    @field_validator("data_dir")
    @classmethod
    def data_dir_must_be_absolute(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("SOVEREIGN_DATA_DIR must be an absolute path")
        return value

    @field_validator("frontend_origin")
    @classmethod
    def frontend_origin_must_be_local(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("SOVEREIGN_FRONTEND_ORIGIN must be a local HTTP origin")
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise ValueError("SOVEREIGN_FRONTEND_ORIGIN must not contain a path, query, or fragment")
        try:
            address = ipaddress.ip_address(parsed.hostname)
        except ValueError as exc:
            raise ValueError(
                "SOVEREIGN_FRONTEND_ORIGIN must use a literal loopback IP address"
            ) from exc
        if not address.is_loopback:
            raise ValueError("SOVEREIGN_FRONTEND_ORIGIN must be loopback-only")
        return value.rstrip("/")

    @field_validator("max_upload_bytes")
    @classmethod
    def upload_limit_must_be_bounded(cls, value: int) -> int:
        if not 1024 <= value <= 25 * 1024 * 1024:
            raise ValueError("SOVEREIGN_MAX_UPLOAD_BYTES must be between 1 KiB and 25 MiB")
        return value

    @field_validator("max_request_bytes")
    @classmethod
    def request_limit_must_cover_upload(cls, value: int, info: object) -> int:
        max_upload = getattr(info, "data", {}).get("max_upload_bytes", 25 * 1024 * 1024)
        if value < max_upload or value > 26 * 1024 * 1024:
            raise ValueError("SOVEREIGN_MAX_REQUEST_BYTES must cover the upload and be at most 26 MiB")
        return value

    @field_validator("max_pdf_pages")
    @classmethod
    def page_limit_must_be_bounded(cls, value: int) -> int:
        if not 1 <= value <= 500:
            raise ValueError("SOVEREIGN_MAX_PDF_PAGES must be between 1 and 500")
        return value

    @field_validator("max_storage_bytes")
    @classmethod
    def storage_limit_must_be_bounded(cls, value: int) -> int:
        if not 25 * 1024 * 1024 <= value <= 2 * 1024 * 1024 * 1024:
            raise ValueError("SOVEREIGN_MAX_STORAGE_BYTES must be between 25 MiB and 2 GiB")
        return value

    @field_validator("max_documents")
    @classmethod
    def document_count_must_be_bounded(cls, value: int) -> int:
        if not 1 <= value <= 500:
            raise ValueError("SOVEREIGN_MAX_DOCUMENTS must be between 1 and 500")
        return value

    @field_validator("ollama_base_url")
    @classmethod
    def inference_endpoint_must_be_loopback(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Ollama endpoint must be an HTTP(S) origin without credentials")
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise ValueError(
                "Ollama endpoint must be a URL origin without path, query, or fragment"
            )
        try:
            address = ipaddress.ip_address(parsed.hostname)
            is_loopback = address.is_loopback
        except ValueError:
            is_loopback = False
        if is_loopback and parsed.scheme != "http":
            raise ValueError("Local Ollama endpoints must use HTTP")
        if not is_loopback and parsed.scheme != "https":
            raise ValueError("Remote Ollama endpoints must use HTTPS")
        return value.rstrip("/")

    @field_validator("ollama_model")
    @classmethod
    def model_name_must_be_safe(cls, value: str) -> str:
        value = value.strip()
        if not value or len(value) > 128 or any(ord(char) < 32 for char in value):
            raise ValueError("SOVEREIGN_OLLAMA_MODEL must be a non-empty model identifier")
        return value

    @field_validator("inference_timeout_seconds")
    @classmethod
    def timeout_must_be_bounded(cls, value: float) -> float:
        if not 1 <= value <= 600:
            raise ValueError("SOVEREIGN_INFERENCE_TIMEOUT_SECONDS must be between 1 and 600")
        return value

    @field_validator("joint_vision_inference_timeout_seconds")
    @classmethod
    def joint_vision_timeout_must_be_bounded(cls, value: float) -> float:
        if not 1 <= value <= 600:
            raise ValueError(
                "SOVEREIGN_JOINT_VISION_INFERENCE_TIMEOUT_SECONDS must be between 1 and 600"
            )
        return value

    @field_validator("coding_inference_timeout_seconds")
    @classmethod
    def coding_timeout_must_be_bounded(cls, value: float) -> float:
        if not 1 <= value <= 600:
            raise ValueError("SOVEREIGN_CODING_INFERENCE_TIMEOUT_SECONDS must be between 1 and 600")
        return value

    @field_validator("retrieval_candidate_limit")
    @classmethod
    def retrieval_candidate_limit_must_be_bounded(cls, value: int) -> int:
        if not 1 <= value <= 32:
            raise ValueError("SOVEREIGN_RETRIEVAL_CANDIDATE_LIMIT must be between 1 and 32")
        return value
