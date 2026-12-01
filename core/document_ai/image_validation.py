"""Sandboxed validation and canonicalization for untrusted raster images."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pymupdf

from core.sandbox.bubblewrap import BubblewrapRunner, OperationProfile, SandboxError

MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_NORMALIZED_BYTES = 5 * 1024 * 1024


class ImageValidationError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class ValidatedImage:
    png_bytes: bytes
    width: int
    height: int
    media_type: str = "image/png"


class ImageValidator(Protocol):
    async def validate(self, content: bytes) -> ValidatedImage: ...


class SandboxedImageValidator:
    """Decode, bound and re-encode images in the fixed no-network Bubblewrap worker."""

    def __init__(self, *, max_input_bytes: int = MAX_IMAGE_BYTES) -> None:
        worker = Path(__file__).with_name("image_validation_worker.py").resolve()
        profile = OperationProfile(
            operation_id="image.validate",
            worker_script=worker,
            mounts=((Path(pymupdf.__file__).resolve().parent, "/opt/pymupdf"),),
            max_input_bytes=max_input_bytes,
            max_output_bytes=8 * 1024 * 1024,
            timeout_seconds=30,
            cpu_seconds=15,
            memory_bytes=512 * 1024 * 1024,
            process_limit=4,
            tmpfs_bytes=4 * 1024 * 1024,
        )
        self.runner = BubblewrapRunner((profile,))

    async def validate(self, content: bytes) -> ValidatedImage:
        if len(content) > MAX_IMAGE_BYTES:
            raise ImageValidationError("image_too_large", "The image exceeds the 25 MiB limit.")
        if not content:
            raise ImageValidationError("invalid_image", "The image file is empty.")
        try:
            output = await self.runner.run("image.validate", content)
        except SandboxError as exc:
            if exc.code == "operation_input_limit_exceeded":
                raise ImageValidationError(
                    "image_too_large", "The image exceeds the 25 MiB limit."
                ) from exc
            raise ImageValidationError(
                "image_sandbox_unavailable",
                "Isolated image validation could not run.",
                503,
            ) from exc
        try:
            payload = json.loads(output)
            if not isinstance(payload, dict):
                raise ValueError("image worker response must be an object")
            error = payload.get("error")
            if isinstance(error, str):
                raise _image_error(error)
            encoded = payload.get("image")
            width = payload.get("width")
            height = payload.get("height")
            if (
                payload.get("format") != "png"
                or not isinstance(encoded, str)
                or not isinstance(width, int)
                or isinstance(width, bool)
                or not isinstance(height, int)
                or isinstance(height, bool)
            ):
                raise ValueError("image worker response fields are invalid")
            normalized = base64.b64decode(encoded, validate=True)
            if (
                not normalized.startswith(b"\x89PNG\r\n\x1a\n")
                or not 1 <= width <= 4096
                or not 1 <= height <= 4096
                or width * height > 12_000_000
                or len(normalized) > MAX_NORMALIZED_BYTES
            ):
                raise ValueError("normalized image bounds are invalid")
            return ValidatedImage(normalized, width, height)
        except ImageValidationError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
            raise ImageValidationError(
                "invalid_image", "The image could not be safely validated."
            ) from exc


def _image_error(code: str) -> ImageValidationError:
    messages = {
        "image_too_large": (413, "The image exceeds the 25 MiB limit."),
        "unsupported_image": (415, "Upload a PNG, JPEG, or TIFF image."),
        "image_page_count_invalid": (422, "Upload one image at a time."),
        "image_dimensions_exceeded": (413, "The image exceeds the 12-megapixel limit."),
        "normalized_image_too_large": (413, "The normalized image exceeds its size limit."),
        "invalid_image": (422, "The image could not be decoded safely."),
    }
    status_code, message = messages.get(code, (422, "The image could not be validated."))
    return ImageValidationError(code, message, status_code)
