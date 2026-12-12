"""PDF extraction adapter that requires Bubblewrap isolation and never falls back."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import pymupdf

import base64
import math
import re

from core.document_ai.pdf import ParsedPage, ParsedPDF, ParsedVisual, PDFInputError
from core.sandbox.bubblewrap import BubblewrapRunner, OperationProfile, SandboxError


class PDFParser(Protocol):
    async def parse(self, content: bytes, max_pages: int) -> ParsedPDF: ...


class SandboxedPDFParser:
    def __init__(self, *, max_input_bytes: int = 25 * 1024 * 1024) -> None:
        package_dir = Path(pymupdf.__file__).resolve().parent
        worker = Path(__file__).with_name("pdf_sandbox_worker.py").resolve()
        profile = OperationProfile(
            operation_id="pdf.text.extract",
            worker_script=worker,
            mounts=((package_dir, "/opt/pymupdf"),),
            max_input_bytes=max_input_bytes,
            max_output_bytes=8 * 1024 * 1024,
            timeout_seconds=45,
            cpu_seconds=30,
            memory_bytes=512 * 1024 * 1024,
            process_limit=8,
            tmpfs_bytes=16 * 1024 * 1024,
        )
        self.runner = BubblewrapRunner((profile,))

    async def parse(self, content: bytes, max_pages: int) -> ParsedPDF:
        try:
            output = await self.runner.run("pdf.text.extract", content)
        except SandboxError as exc:
            if str(exc) == "operation_input_limit_exceeded":
                raise PDFInputError(
                    "request_too_large", "The uploaded file exceeds the size limit."
                )
            raise PDFInputError(
                "sandbox_unavailable", "Isolated PDF extraction could not run."
            ) from exc
        try:
            result = json.loads(output)
            if isinstance(result, dict) and isinstance(result.get("error"), str):
                raise _worker_error(result["error"])
            if not isinstance(result, dict) or not isinstance(result.get("pages"), list):
                raise PDFInputError("extraction_failed", "The PDF text could not be extracted.")
            page_count = result.get("page_count")
            if not isinstance(page_count, int) or isinstance(page_count, bool):
                raise PDFInputError("extraction_failed", "The PDF text could not be extracted.")
            if page_count > max_pages:
                raise PDFInputError(
                    "page_limit_exceeded", "The PDF exceeds the configured page limit."
                )
            pages = tuple(_parsed_page(item) for item in result["pages"] if isinstance(item, dict))
            if len(pages) != page_count or any(
                page.page_number != index + 1 for index, page in enumerate(pages)
            ):
                raise PDFInputError("extraction_failed", "The PDF text could not be extracted.")
            raw_visuals = result.get("visuals", [])
            if not isinstance(raw_visuals, list):
                raise PDFInputError("extraction_failed", "PDF visuals could not be extracted.")
            visuals = tuple(_parsed_visual(item) for item in raw_visuals if isinstance(item, dict))
            if len(visuals) != len(raw_visuals):
                raise PDFInputError("extraction_failed", "PDF visuals could not be extracted.")
            return ParsedPDF(
                page_count=page_count,
                pages=pages,
                visuals=visuals,
                metadata=_parsed_metadata(result.get("metadata")),
                toc=_parsed_toc(result.get("toc"), page_count),
            )
        except PDFInputError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise PDFInputError(
                "extraction_failed", "The PDF text could not be extracted."
            ) from exc


def _worker_error(code: str) -> PDFInputError:
    messages = {
        "unsupported_document": (
            "unsupported_document",
            "Upload an unencrypted PDF or PNG, JPEG, or TIFF image document.",
        ),
        "extraction_failed": ("extraction_failed", "The PDF text could not be extracted."),
        "no_extractable_text": (
            "no_extractable_text",
            "No readable text was found in the document.",
        ),
        "ocr_unavailable": (
            "ocr_unavailable",
            "Local OCR is unavailable; install the configured Tesseract runtime and English data.",
        ),
        "ocr_timeout": ("ocr_timeout", "Local OCR exceeded its time limit."),
        "ocr_failed": ("ocr_failed", "Local OCR could not process a scanned page."),
        "page_limit_exceeded": (
            "page_limit_exceeded",
            "The PDF exceeds the configured page limit.",
        ),
        "extraction_output_limit_exceeded": (
            "extraction_output_limit_exceeded",
            "The extracted text exceeds the configured output limit.",
        ),
        "request_too_large": ("request_too_large", "The uploaded file exceeds the size limit."),
    }
    error_code, message = messages.get(
        code, ("extraction_failed", "The PDF text could not be extracted.")
    )
    return PDFInputError(error_code, message)


def _parsed_page(item: dict[str, object]) -> ParsedPage:
    page_number = item.get("page_number")
    text = item.get("text")
    method = item.get("extraction_method", "text")
    confidence = item.get("ocr_confidence")
    if (
        not isinstance(page_number, int)
        or isinstance(page_number, bool)
        or not isinstance(text, str)
        or method not in {"text", "ocr"}
        or (
            confidence is not None
            and (
                not isinstance(confidence, (int, float))
                or isinstance(confidence, bool)
                or not 0 <= confidence <= 1
            )
        )
        or (method == "text" and confidence is not None)
    ):
        raise PDFInputError("extraction_failed", "The document text could not be extracted.")
    raw_hints = item.get("heading_hints", [])
    hints = tuple(
        hint.strip()
        for hint in (raw_hints if isinstance(raw_hints, list) else [])
        if isinstance(hint, str) and hint.strip()
    )[:24]
    return ParsedPage(
        page_number=page_number,
        text=text,
        extraction_method=method,
        ocr_confidence=confidence,
        heading_hints=hints,
    )


def _parsed_metadata(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    return {
        key: value.strip()[:512]
        for key, value in raw.items()
        if isinstance(key, str) and isinstance(value, str) and value.strip()
    }


def _parsed_toc(raw: object, page_count: int) -> tuple[tuple[int, str, int], ...]:
    if not isinstance(raw, list):
        return ()
    entries: list[tuple[int, str, int]] = []
    for item in raw[:512]:
        if (
            isinstance(item, list)
            and len(item) == 3
            and isinstance(item[0], int)
            and not isinstance(item[0], bool)
            and 1 <= item[0] <= 6
            and isinstance(item[1], str)
            and item[1].strip()
            and isinstance(item[2], int)
            and not isinstance(item[2], bool)
            and 1 <= item[2] <= page_count
        ):
            entries.append((item[0], item[1].strip()[:240], item[2]))
    return tuple(entries)


def _parsed_visual(item: dict[str, object]) -> ParsedVisual:
    visual_id, page_number, bbox = item.get("visual_id"), item.get("page_number"), item.get("bbox")
    encoded, kind = item.get("image_png"), item.get("kind")
    if (
        not isinstance(visual_id, str) or not re.fullmatch(r"p[1-9][0-9]*-v[1-9][0-9]*", visual_id)
        or not isinstance(page_number, int) or isinstance(page_number, bool) or page_number < 1
        or not isinstance(bbox, list) or len(bbox) != 4
        or any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in bbox)
        or any(not math.isfinite(value) for value in bbox)
        or bbox[2] <= bbox[0]
        or bbox[3] <= bbox[1]
        or kind not in {"embedded_image", "vector_diagram"}
        or not isinstance(encoded, str)
        or any(not isinstance(item.get(key, ""), str) for key in ("caption", "surrounding_text", "ocr_text"))
    ):
        raise PDFInputError("extraction_failed", "PDF visual metadata is invalid.")
    try:
        image = base64.b64decode(encoded, validate=True) if encoded else b""
    except ValueError as exc:
        raise PDFInputError("extraction_failed", "PDF visual image data is invalid.") from exc
    if len(image) > 6 * 1024 * 1024:
        raise PDFInputError("extraction_failed", "A PDF visual exceeds the image limit.")
    return ParsedVisual(
        visual_id=visual_id,
        page_number=page_number,
        bbox=tuple(float(value) for value in bbox),
        kind=kind,
        image_png=image,
        caption=item.get("caption", ""),
        surrounding_text=item.get("surrounding_text", ""),
        ocr_text=item.get("ocr_text", ""),
    )
