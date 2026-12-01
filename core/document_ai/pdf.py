"""Digital-text PDF extraction with page attribution."""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf


class PDFInputError(Exception):
    """A PDF cannot be safely accepted as an MVP digital-text document."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ParsedPage:
    page_number: int
    text: str
    extraction_method: str = "text"
    ocr_confidence: float | None = None


@dataclass(frozen=True, slots=True)
class ParsedPDF:
    page_count: int
    pages: tuple[ParsedPage, ...]


def parse_pdf(content: bytes, max_pages: int = 500) -> ParsedPDF:
    """Unsandboxed parser for trusted tests only; production uses SandboxedPDFParser."""

    if len(content) < 8 or b"%PDF-" not in content[:1024]:
        raise PDFInputError("unsupported_document", "The uploaded file is not a PDF.")

    try:
        document = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise PDFInputError("extraction_failed", "The PDF could not be opened.") from exc

    try:
        if document.needs_pass:
            raise PDFInputError("unsupported_document", "Encrypted PDFs are not supported.")
        if document.page_count < 1:
            raise PDFInputError("unsupported_document", "The PDF contains no pages.")
        if document.page_count > max_pages:
            raise PDFInputError("page_limit_exceeded", "The PDF exceeds the configured page limit.")

        pages = tuple(
            ParsedPage(
                page_number=index + 1, text=document.load_page(index).get_text("text").strip()
            )
            for index in range(document.page_count)
        )
        if not any(page.text for page in pages):
            raise PDFInputError(
                "no_extractable_text",
                "No digital text was found. Scanned PDFs are not supported in this release.",
            )
        return ParsedPDF(page_count=document.page_count, pages=pages)
    except PDFInputError:
        raise
    except Exception as exc:
        raise PDFInputError("extraction_failed", "The PDF text could not be extracted.") from exc
    finally:
        document.close()
