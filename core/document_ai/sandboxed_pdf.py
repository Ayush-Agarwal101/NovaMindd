"""PDF extraction adapter that requires Bubblewrap isolation and never falls back."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import pymupdf

from core.document_ai.pdf import ParsedPage, ParsedPDF, PDFInputError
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
            return ParsedPDF(page_count=page_count, pages=pages)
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
    return ParsedPage(
        page_number=page_number,
        text=text,
        extraction_method=method,
        ocr_confidence=confidence,
    )
