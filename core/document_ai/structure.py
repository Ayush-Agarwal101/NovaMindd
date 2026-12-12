"""Shared deterministic document structure detection for PDF and OCR documents."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from core.retrieval.search import make_chunks, normalize_text

if TYPE_CHECKING:
    from core.document_ai.pdf import ParsedPDF
    from core.retrieval.search import _Chunk

DetectionMethod = Literal["pdf_toc", "pdf_formatting", "heading_pattern", "layout_pattern", "fallback"]
ConfidenceLevel = Literal["reliable", "heuristic"]
SectionRole = Literal[
    "table_of_contents",
    "abstract",
    "executive_summary",
    "chapter",
    "section",
    "subsection",
    "conclusion",
    "recommendations",
    "appendix",
    "references",
    "body",
]

_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_CHAPTER_RE = re.compile(r"^(?:Chapter|CHAPTER)\s+(\d+|[IVXLCDM]+)(?:[:.\s-]+(.*))?$")
_SECTION_NUM_RE = re.compile(r"^(?:Section|SECTION)\s+(\d+(?:\.\d+)*)(?:[:.\s-]+(.*))?$")
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z][^\n]{1,110})$")
_APPENDIX_RE = re.compile(r"^(?:Appendix|APPENDIX)\s+([A-Z0-9]+)(?:[:.\s-]+(.*))?$")
_TOC_LINE_RE = re.compile(r"^(.{3,100}?)\s*(?:\.{2,}|\s{2,})\s*(\d{1,4})\s*$")
_BARE_PAGE_NUMBER_RE = re.compile(r"^(?:page\s*)?\d{1,4}(?:\s*/\s*\d{1,4})?$", re.IGNORECASE)

_SPECIAL_ROLE_PATTERNS: tuple[tuple[re.Pattern[str], SectionRole, int], ...] = (
    (re.compile(r"^(?:table of contents|contents)$", re.IGNORECASE), "table_of_contents", 1),
    (re.compile(r"^abstract$", re.IGNORECASE), "abstract", 1),
    (re.compile(r"^executive\s+summary$", re.IGNORECASE), "executive_summary", 1),
    (re.compile(r"^(?:conclusions?|main\s+conclusions?|summary\s+and\s+conclusions?)$", re.IGNORECASE), "conclusion", 1),
    (re.compile(r"^(?:recommendations?|key\s+recommendations?|next\s+steps)$", re.IGNORECASE), "recommendations", 1),
    (re.compile(r"^(?:references|bibliography|works\s+cited)$", re.IGNORECASE), "references", 1),
)


@dataclass(frozen=True, slots=True)
class TocEntry:
    level: int
    title: str
    page_number: int | None
    source: Literal["pdf_outline", "text_toc"]


@dataclass(frozen=True, slots=True)
class DocumentSection:
    section_id: str
    document_id: str
    parent_id: str | None
    title: str
    level: int
    role: SectionRole
    page_start: int
    page_end: int
    chunk_ids: tuple[str, ...]
    paragraph_count: int
    detection_method: DetectionMethod
    confidence: ConfidenceLevel
    start_char: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "section_id": self.section_id,
            "parent_id": self.parent_id,
            "title": self.title,
            "level": self.level,
            "role": self.role,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "chunk_ids": list(self.chunk_ids),
            "paragraph_count": self.paragraph_count,
            "detection_method": self.detection_method,
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class DocumentStructure:
    document_id: str
    title: str | None
    metadata: dict[str, str]
    table_of_contents: tuple[TocEntry, ...]
    sections: tuple[DocumentSection, ...]
    has_explicit_structure: bool
    detection_summary: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "metadata": dict(self.metadata),
            "has_explicit_structure": self.has_explicit_structure,
            "detection_summary": dict(self.detection_summary),
            "table_of_contents": [
                {
                    "level": item.level,
                    "title": item.title,
                    "page_number": item.page_number,
                    "source": item.source,
                }
                for item in self.table_of_contents
            ],
            "sections": [section.to_dict() for section in self.sections],
        }


@dataclass(slots=True)
class _DetectedHeading:
    page_number: int
    line_index: int
    char_offset: int
    title: str
    level: int
    role: SectionRole
    detection_method: DetectionMethod
    confidence: ConfidenceLevel
    paragraphs: list[str] = field(default_factory=list)


def _normalize_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _repeated_boundary_lines(normalized_pages: list[tuple[int, list[str]]]) -> set[str]:
    """Identify repeated running headers/footers across multi-page documents."""
    if len(normalized_pages) < 3:
        return set()
    edge_counts: Counter[str] = Counter()
    for _, lines in normalized_pages:
        non_empty = [line.strip() for line in lines if line.strip()]
        if not non_empty:
            continue
        candidates = set(non_empty[:2] + non_empty[-2:])
        for line in candidates:
            if len(line) <= 120:
                edge_counts[line] += 1
    threshold = max(3, (len(normalized_pages) + 1) // 2)
    return {line for line, count in edge_counts.items() if count >= threshold}


def _classify_role(title: str, default_role: SectionRole = "section") -> tuple[SectionRole, int | None]:
    for pattern, role, level in _SPECIAL_ROLE_PATTERNS:
        if pattern.match(title.strip()):
            return role, level
    if _APPENDIX_RE.match(title.strip()):
        return "appendix", 1
    if _CHAPTER_RE.match(title.strip()):
        return "chapter", 1
    return default_role, None


def _is_plausible_heading_line(line: str, repeated_edges: set[str]) -> bool:
    stripped = line.strip()
    if (
        not stripped
        or len(stripped) < 3
        or len(stripped) > 120
        or stripped in repeated_edges
        or _BARE_PAGE_NUMBER_RE.match(stripped)
        or stripped.endswith((".", "!", "?", ";", ","))
        or stripped.startswith(("-", "*", "•"))
    ):
        return False
    return any(ch.isalpha() for ch in stripped)


def _parse_explicit_heading(line: str, repeated_edges: set[str]) -> tuple[str, int, SectionRole] | None:
    stripped = line.strip()
    if not _is_plausible_heading_line(stripped, repeated_edges):
        return None

    if match := _MARKDOWN_HEADING_RE.match(stripped):
        level = min(4, len(match.group(1)))
        title = match.group(2).strip()
        role, special_level = _classify_role(title, "subsection" if level >= 2 else "section")
        return title, special_level or level, role

    if _CHAPTER_RE.match(stripped):
        return stripped, 1, "chapter"

    if _APPENDIX_RE.match(stripped):
        return stripped, 1, "appendix"

    if match := _SECTION_NUM_RE.match(stripped):
        depth = match.group(1).count(".") + 1
        return stripped, min(4, depth), "subsection" if depth >= 2 else "section"

    if match := _NUMBERED_HEADING_RE.match(stripped):
        number_part, body = match.group(1), match.group(2)
        words = body.split()
        depth = number_part.count(".") + 1
        # Avoid mistaking single-level numbered list items ("1. Check the pressure") for headings
        # unless short and title-like without lowercase prose filler.
        if depth == 1 and len(words) > 8:
            return None
        role, special_level = _classify_role(body, "subsection" if depth >= 2 else "section")
        return stripped, special_level or min(4, depth), role

    role, special_level = _classify_role(stripped)
    if special_level is not None:
        return stripped, special_level, role

    return None


def _looks_like_heuristic_heading(
    line: str,
    prev_blank: bool,
    next_blank: bool,
    repeated_edges: set[str],
    is_ocr: bool,
) -> bool:
    stripped = line.strip()
    if not _is_plausible_heading_line(stripped, repeated_edges):
        return False
    if len(stripped) > 80:
        return False
    words = stripped.split()
    if len(words) > 9 or not (prev_blank and next_blank):
        return False
    if is_ocr and len(words) < 2 and not stripped.isupper():
        return False
    # Either ALL CAPS heading or Title-Case short standalone heading.
    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    if not alpha_chars:
        return False
    if stripped.isupper() and len(alpha_chars) >= 4:
        return True
    capitalized = sum(1 for word in words if word[0].isupper())
    return len(words) >= 2 and capitalized >= max(2, len(words) - 1)


def _extract_text_toc(
    normalized_pages: list[tuple[int, list[str]]],
    page_count: int,
) -> tuple[TocEntry, ...]:
    entries: list[TocEntry] = []
    for _, lines in normalized_pages[:10]:
        in_toc = False
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if re.match(r"^(?:table of contents|contents)$", stripped, re.IGNORECASE):
                in_toc = True
                continue
            if not in_toc:
                continue
            match = _TOC_LINE_RE.match(stripped)
            if match is None:
                if entries:
                    break
                continue
            title = match.group(1).strip()
            page_num = int(match.group(2))
            if not 1 <= page_num <= page_count:
                continue
            num_match = _NUMBERED_HEADING_RE.match(title)
            level = min(4, num_match.group(1).count(".") + 1) if num_match else 1
            entries.append(TocEntry(level=level, title=title, page_number=page_num, source="text_toc"))
        if entries:
            break
    return tuple(entries)


def _detect_title(
    document: ParsedPDF,
    normalized_pages: list[tuple[int, list[str]]],
    repeated_edges: set[str],
) -> str | None:
    meta_title = document.metadata.get("title", "").strip()
    if meta_title and meta_title.casefold() not in {"untitled", "document"} and not meta_title.lower().endswith(".pdf"):
        return meta_title
    if not normalized_pages:
        return None
    _, first_lines = normalized_pages[0]
    first_hints = { _normalize_key(hint) for hint in document.pages[0].heading_hints }
    for line in first_lines[:8]:
        stripped = line.strip()
        if not stripped or stripped in repeated_edges or _BARE_PAGE_NUMBER_RE.match(stripped):
            continue
        if _normalize_key(stripped) in first_hints and len(stripped) <= 140:
            return stripped
    for line in first_lines[:4]:
        stripped = line.strip()
        if (
            stripped
            and stripped not in repeated_edges
            and not _BARE_PAGE_NUMBER_RE.match(stripped)
            and 4 <= len(stripped) <= 120
            and not stripped.endswith((".", "!", "?", ";", ","))
        ):
            return stripped
    return None


def _count_paragraphs(lines: Sequence[str]) -> int:
    text = "\n".join(lines).strip()
    if not text:
        return 0
    return len([block for block in re.split(r"\n\s*\n", text) if block.strip()])


def detect_document_structure(
    document_id: str,
    document: ParsedPDF,
    chunks: Sequence[_Chunk] | None = None,
) -> DocumentStructure:
    """Detect logical document structure and map sections to existing retrieval chunks."""
    resolved_chunks = list(chunks) if chunks is not None else make_chunks(document_id, document)
    normalized_pages: list[tuple[int, list[str]]] = [
        (page.page_number, normalize_text(page.text).splitlines())
        for page in document.pages
    ]
    repeated_edges = _repeated_boundary_lines(normalized_pages)

    outline_toc = tuple(
        TocEntry(level=level, title=title, page_number=page_num, source="pdf_outline")
        for level, title, page_num in document.toc
    )
    text_toc = () if outline_toc else _extract_text_toc(normalized_pages, document.page_count)
    table_of_contents = outline_toc or text_toc

    toc_by_page: dict[int, dict[str, TocEntry]] = {}
    for entry in outline_toc:
        if entry.page_number is not None:
            toc_by_page.setdefault(entry.page_number, {})[_normalize_key(entry.title)] = entry

    headings: list[_DetectedHeading] = []
    pre_heading_lines: list[str] = []

    for page_idx, (page_number, lines) in enumerate(normalized_pages):
        page_obj = document.pages[page_idx]
        is_ocr = page_obj.extraction_method == "ocr"
        hint_map = {_normalize_key(hint): hint for hint in page_obj.heading_hints}
        page_toc = toc_by_page.get(page_number, {})

        char_offset = 0
        for line_idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped:
                if headings:
                    headings[-1].paragraphs.append("")
                else:
                    pre_heading_lines.append("")
                char_offset += len(raw_line) + 1
                continue

            prev_blank = line_idx == 0 or not lines[line_idx - 1].strip()
            next_blank = line_idx == len(lines) - 1 or not lines[line_idx + 1].strip()
            key = _normalize_key(stripped)

            detected: _DetectedHeading | None = None
            if toc_entry := page_toc.get(key):
                role, special_level = _classify_role(
                    toc_entry.title, "subsection" if toc_entry.level >= 2 else "section"
                )
                detected = _DetectedHeading(
                    page_number=page_number,
                    line_index=line_idx,
                    char_offset=char_offset,
                    title=toc_entry.title,
                    level=special_level or toc_entry.level,
                    role=role,
                    detection_method="pdf_toc",
                    confidence="reliable",
                )
            elif parsed := _parse_explicit_heading(stripped, repeated_edges):
                title, level, role = parsed
                detected = _DetectedHeading(
                    page_number=page_number,
                    line_index=line_idx,
                    char_offset=char_offset,
                    title=title,
                    level=level,
                    role=role,
                    detection_method="heading_pattern",
                    confidence="reliable",
                )
            elif key in hint_map and _is_plausible_heading_line(stripped, repeated_edges):
                role, special_level = _classify_role(stripped, "section")
                detected = _DetectedHeading(
                    page_number=page_number,
                    line_index=line_idx,
                    char_offset=char_offset,
                    title=stripped,
                    level=special_level or 1,
                    role=role,
                    detection_method="pdf_formatting",
                    confidence="reliable",
                )
            elif _looks_like_heuristic_heading(stripped, prev_blank, next_blank, repeated_edges, is_ocr):
                role, special_level = _classify_role(stripped, "section")
                detected = _DetectedHeading(
                    page_number=page_number,
                    line_index=line_idx,
                    char_offset=char_offset,
                    title=stripped,
                    level=special_level or 1,
                    role=role,
                    detection_method="layout_pattern",
                    confidence="heuristic",
                )

            if detected is not None:
                headings.append(detected)
            elif headings:
                headings[-1].paragraphs.append(stripped)
            else:
                pre_heading_lines.append(stripped)
            char_offset += len(raw_line) + 1

    title = _detect_title(document, normalized_pages, repeated_edges)
    metadata = dict(document.metadata)
    methods = sorted({page.extraction_method for page in document.pages})
    if methods:
        metadata["extraction_methods"] = ",".join(methods)

    if not headings:
        body_chunk_ids = tuple(chunk.evidence_id for chunk in resolved_chunks)
        fallback_section = DocumentSection(
            section_id=f"{document_id}:sec:0",
            document_id=document_id,
            parent_id=None,
            title=title or "Document Body",
            level=1,
            role="body",
            page_start=1,
            page_end=max(1, document.page_count),
            chunk_ids=body_chunk_ids,
            paragraph_count=sum(_count_paragraphs(lines) for _, lines in normalized_pages),
            detection_method="fallback",
            confidence="heuristic",
        )
        return DocumentStructure(
            document_id=document_id,
            title=title,
            metadata=metadata,
            table_of_contents=table_of_contents,
            sections=(fallback_section,),
            has_explicit_structure=False,
            detection_summary={"fallback": 1, "heuristic": 1},
        )

    # Assign section IDs, parent-child hierarchy, page ranges, and chunk mappings.
    section_ids = [f"{document_id}:sec:{idx}" for idx in range(len(headings))]
    parent_ids: list[str | None] = []
    stack: list[tuple[int, str]] = []
    for idx, item in enumerate(headings):
        while stack and stack[-1][0] >= item.level:
            stack.pop()
        parent_ids.append(stack[-1][1] if stack else None)
        stack.append((item.level, section_ids[idx]))

    page_ends: list[int] = []
    for idx, item in enumerate(headings):
        last_child_page = item.page_number
        end_page = document.page_count
        for nxt in headings[idx + 1 :]:
            if nxt.level <= item.level:
                end_page = max(last_child_page, nxt.page_number - 1)
                break
            last_child_page = max(last_child_page, nxt.page_number)
        page_ends.append(min(document.page_count, end_page))

    # Map retrieval chunks to their owning section deterministically.
    chunk_buckets: list[list[str]] = [[] for _ in headings]
    for chunk in resolved_chunks:
        matched_idx: int | None = None
        if chunk.section:
            target_key = _normalize_key(chunk.section)
            for idx, item in enumerate(headings):
                if item.page_number <= chunk.page_number and _normalize_key(item.title) == target_key:
                    matched_idx = idx
                    break
        if matched_idx is None:
            # Find the latest heading on or before chunk.page_number.
            for idx, item in enumerate(headings):
                if item.page_number <= chunk.page_number:
                    matched_idx = idx
                else:
                    break
        if matched_idx is None:
            matched_idx = 0
        chunk_buckets[matched_idx].append(chunk.evidence_id)

    sections = tuple(
        DocumentSection(
            section_id=section_ids[idx],
            document_id=document_id,
            parent_id=parent_ids[idx],
            title=item.title,
            level=item.level,
            role=item.role,
            page_start=item.page_number,
            page_end=page_ends[idx],
            chunk_ids=tuple(chunk_buckets[idx]),
            paragraph_count=_count_paragraphs(item.paragraphs),
            detection_method=item.detection_method,
            confidence=item.confidence,
            start_char=item.char_offset,
        )
        for idx, item in enumerate(headings)
    )

    summary_counts: Counter[str] = Counter()
    for section in sections:
        summary_counts[section.detection_method] += 1
        summary_counts[section.confidence] += 1

    return DocumentStructure(
        document_id=document_id,
        title=title,
        metadata=metadata,
        table_of_contents=table_of_contents,
        sections=sections,
        has_explicit_structure=any(s.confidence == "reliable" for s in sections),
        detection_summary=dict(summary_counts),
    )
