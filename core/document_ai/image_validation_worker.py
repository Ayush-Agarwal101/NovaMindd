"""Fixed sandbox worker that decodes and normalizes one untrusted raster image."""

from __future__ import annotations

import base64
import json
import math
import sys

MAX_INPUT_BYTES = 25 * 1024 * 1024
MAX_OUTPUT_IMAGE_BYTES = 5 * 1024 * 1024
MAX_SIDE_PIXELS = 4096
MAX_TOTAL_PIXELS = 12_000_000


def main() -> int:
    content = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(content) > MAX_INPUT_BYTES:
        return _emit_error("image_too_large")
    image_type = _image_type(content)
    if image_type is None:
        return _emit_error("unsupported_image")

    try:
        import pymupdf

        document = pymupdf.open(stream=content, filetype=image_type)
        try:
            if document.page_count != 1:
                return _emit_error("image_page_count_invalid")
            page = document.load_page(0)
            bounds = page.rect
            image_info = page.get_image_info()
            if len(image_info) != 1:
                return _emit_error("invalid_image")
            source_width = image_info[0].get("width")
            source_height = image_info[0].get("height")
            if (
                not math.isfinite(bounds.width)
                or not math.isfinite(bounds.height)
                or bounds.width <= 0
                or bounds.height <= 0
                or not isinstance(source_width, int)
                or not isinstance(source_height, int)
                or source_width < 1
                or source_height < 1
                or source_width > MAX_SIDE_PIXELS
                or source_height > MAX_SIDE_PIXELS
                or source_width * source_height > MAX_TOTAL_PIXELS
            ):
                return _emit_error("image_dimensions_exceeded")
            matrix = pymupdf.Matrix(
                source_width / bounds.width,
                source_height / bounds.height,
            )
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            if (
                pixmap.width > MAX_SIDE_PIXELS
                or pixmap.height > MAX_SIDE_PIXELS
                or pixmap.width * pixmap.height > MAX_TOTAL_PIXELS
            ):
                return _emit_error("image_dimensions_exceeded")
            normalized = pixmap.tobytes("png")
            if len(normalized) > MAX_OUTPUT_IMAGE_BYTES:
                return _emit_error("normalized_image_too_large")
            response = {
                "format": "png",
                "width": pixmap.width,
                "height": pixmap.height,
                "image": base64.b64encode(normalized).decode("ascii"),
            }
            sys.stdout.write(json.dumps(response, separators=(",", ":")))
            return 0
        finally:
            document.close()
    except Exception:
        return _emit_error("invalid_image")


def _image_type(content: bytes) -> str | None:
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if content.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if content.startswith((b"II*\x00", b"MM\x00*")):
        return "tiff"
    return None


def _emit_error(code: str) -> int:
    sys.stdout.write(json.dumps({"error": code}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
