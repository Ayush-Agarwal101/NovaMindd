"""Digital-text PDF extraction with page attribution."""

from __future__ import annotations

from dataclasses import dataclass, field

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
    heading_hints: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ParsedVisual:
    visual_id: str
    page_number: int
    bbox: tuple[float, float, float, float]
    kind: str
    image_png: bytes
    caption: str = ""
    surrounding_text: str = ""
    ocr_text: str = ""


@dataclass(frozen=True, slots=True)
class ParsedPDF:
    page_count: int
    pages: tuple[ParsedPage, ...]
    visuals: tuple[ParsedVisual, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)
    toc: tuple[tuple[int, str, int], ...] = ()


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
                page_number=index + 1,
                text=(page := document.load_page(index)).get_text("text").strip(),
                heading_hints=_page_heading_hints(page),
            )
            for index in range(document.page_count)
        )
        if not any(page.text for page in pages):
            raise PDFInputError(
                "no_extractable_text",
                "No digital text was found. Scanned PDFs are not supported in this release.",
            )
        return ParsedPDF(
            page_count=document.page_count,
            pages=pages,
            metadata=_clean_metadata(document.metadata),
            toc=_clean_toc(document.get_toc(simple=True), document.page_count),
        )
    except PDFInputError:
        raise
    except Exception as exc:
        raise PDFInputError("extraction_failed", "The PDF text could not be extracted.") from exc
    finally:
        document.close()


def _clean_metadata(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, str] = {}
    for key in ("title", "author", "subject", "keywords", "creator"):
        value = raw.get(key)
        if isinstance(value, str):
            text = " ".join(value.split()).strip()
            if text:
                cleaned[key] = text[:512]
    return cleaned


def _clean_toc(raw: object, page_count: int) -> tuple[tuple[int, str, int], ...]:
    if not isinstance(raw, list):
        return ()
    entries: list[tuple[int, str, int]] = []
    for item in raw[:512]:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        level, title, page_num = item[0], item[1], item[2]
        if (
            isinstance(level, int)
            and not isinstance(level, bool)
            and 1 <= level <= 6
            and isinstance(title, str)
            and isinstance(page_num, int)
            and not isinstance(page_num, bool)
            and 1 <= page_num <= page_count
        ):
            clean_title = " ".join(title.split()).strip()
            if clean_title:
                entries.append((level, clean_title[:240], page_num))
    return tuple(entries)


def _page_heading_hints(page: object) -> tuple[str, ...]:
    try:
        info = page.get_text("dict")  # type: ignore[attr-defined]
    except Exception:
        return ()
    if not isinstance(info, dict):
        return ()
    span_sizes: list[float] = []
    line_candidates: list[tuple[str, float, bool]] = []
    for block in info.get("blocks", ()):
        if not isinstance(block, dict) or block.get("type", 0) != 0:
            continue
        for line in block.get("lines", ()):
            if not isinstance(line, dict):
                continue
            parts: list[str] = []
            sizes: list[float] = []
            bold = False
            for span in line.get("spans", ()):
                if not isinstance(span, dict):
                    continue
                text = span.get("text", "")
                if isinstance(text, str) and text.strip():
                    parts.append(text)
                    size = span.get("size")
                    if isinstance(size, (int, float)) and size > 0:
                        sizes.append(float(size))
                        span_sizes.extend([float(size)] * max(1, len(text.strip())))
                    flags = span.get("flags", 0)
                    if isinstance(flags, int) and (flags & 16):
                        bold = True
            joined = " ".join("".join(parts).split()).strip()
            if joined and sizes:
                line_candidates.append((joined, max(sizes), bold))
    if not span_sizes or not line_candidates:
        return ()
    sorted_sizes = sorted(span_sizes)
    body_size = sorted_sizes[len(sorted_sizes) // 2]
    hints: list[str] = []
    for text, size, bold in line_candidates:
        if len(text) > 120 or text.endswith((".", "!", "?", ";", ",")):
            continue
        if size >= body_size * 1.15 or (bold and size >= body_size * 0.98 and len(text) <= 90):
            if text not in hints:
                hints.append(text)
        if len(hints) >= 24:
            break
    return tuple(hints)
