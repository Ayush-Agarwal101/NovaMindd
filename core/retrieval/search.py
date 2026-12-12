"""Page-aware chunking and BM25-style lexical retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.document_ai.pdf import ParsedPDF

TOKEN_PATTERN = re.compile(r"[\w]+", re.UNICODE)
SECTION_BREAK = re.compile(
    r"\n+(?=(?:#{1,6}\s+\S|(?:Section|SECTION|Chapter|CHAPTER)\s+\d+|\d+(?:\.\d+)+\.?\s+[A-Z]))"
)
PARAGRAPH_BREAK = re.compile(r"\n(?:[ \t]*\n)+")
SENTENCE_BREAK = re.compile(r"[.!?…][\"'’”\])}]*\s+")
WORD_BREAK = re.compile(r"\s+")
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SECTION_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+(.+)|((?:Section|SECTION|Chapter|CHAPTER)\s+\d+(?:\.\d+)*(?:[:.\s-].*)?)|(\d+(?:\.\d+)+\.?\s+[A-Z][^\n]{1,100}))$"
)
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 160
MAX_EVIDENCE_ITEMS = 6
MAX_EVIDENCE_CHARS = 12000
SUMMARY_SOURCE_CHUNK_CHARS = 6000
SUMMARY_BATCH_CHARS = 8000
SUMMARY_MAX_BATCHES = 96
SUMMARY_MAX_INPUT_BYTES = 4 * 1024 * 1024
SUMMARY_MAX_PAGE_BYTES = 100 * 1024


@dataclass(frozen=True, slots=True)
class Evidence:
    evidence_id: str
    document_id: str
    page_number: int
    text: str
    score: float
    visual_id: str | None = None
    section: str | None = None


@dataclass(frozen=True, slots=True)
class _Chunk:
    evidence_id: str
    document_id: str
    page_number: int
    text: str
    tokens: tuple[str, ...]
    visual_id: str | None = None
    section: str | None = None


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(
        token
        for match in TOKEN_PATTERN.findall(text)
        if (token := match.casefold()) not in STOPWORDS
    )


def normalize_text(text: str) -> str:
    """Normalize PDF/OCR whitespace and hyphenation while preserving paragraph breaks."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = _HYPHEN_WRAP_RE.sub(r"\1\2", cleaned)
    lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    normalized = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", normalized).strip()


def _extract_section_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 120 or stripped.endswith((".", "!", "?", ";", ",")):
        return None
    match = _SECTION_HEADING_RE.match(stripped)
    if match is None:
        return None
    heading = next((group for group in match.groups() if group), "").strip()
    return heading or None


def _section_for_span(
    source: str, start: int, end: int, inherited_section: str | None
) -> tuple[str | None, str | None]:
    """Return (chunk_section, updated_active_section) for source[start:end]."""
    active = inherited_section
    for line in source[:start].splitlines():
        if heading := _extract_section_heading(line):
            active = heading
    chunk_section = active
    first_in_span = True
    for line in source[start:end].splitlines():
        if heading := _extract_section_heading(line):
            if first_in_span:
                chunk_section = heading
                first_in_span = False
            active = heading
    return chunk_section, active


def _boundaries(pattern: re.Pattern[str], text: str, start: int, end: int) -> list[int]:
    return [start + match.end() for match in pattern.finditer(text[start:end])]


def _split_spans(text: str, max_chars: int, overlap_chars: int) -> list[tuple[int, int]]:
    """Split at section, paragraph, sentence, then word boundaries with word-safe overlap."""
    source = normalize_text(text)
    if not source:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(source):
        hard_end = min(len(source), start + max_chars)
        if hard_end == len(source):
            end = hard_end
        else:
            preferred: list[int] = []
            for pattern in (SECTION_BREAK, PARAGRAPH_BREAK, SENTENCE_BREAK, WORD_BREAK):
                preferred = [
                    point for point in _boundaries(pattern, source, start, hard_end) if point > start
                ]
                if preferred:
                    break
            end = preferred[-1] if preferred else hard_end
        if end <= start:
            end = hard_end
        spans.append((start, end))
        if end >= len(source):
            break
        if overlap_chars <= 0:
            start = end
            continue
        target = max(start + 1, end - overlap_chars)
        if source[target - 1].isspace():
            next_start = target
        else:
            candidates = [
                point for point in _boundaries(WORD_BREAK, source, target, end) if start < point < end
            ]
            next_start = candidates[0] if candidates else end
        start = next_start if next_start > start else end
    return spans


def truncate_at_boundary(text: str, max_chars: int) -> str:
    """Truncate text at a sentence or word boundary within max_chars when possible."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if text[max_chars].isspace():
        return text[:max_chars].rstrip()
    for pattern in (SENTENCE_BREAK, WORD_BREAK):
        points = _boundaries(pattern, text, 0, max_chars)
        if points:
            candidate = text[: points[-1]].rstrip()
            if candidate:
                return candidate
    return text[:max_chars]


def split_text(text: str, *, max_chars: int, overlap_chars: int = 0) -> list[str]:
    """Return bounded text chunks with readable boundaries and optional overlap."""
    if max_chars < 1 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size")
    source = normalize_text(text)
    return [
        source[start:end].strip() for start, end in _split_spans(source, max_chars, overlap_chars)
    ]


def page_chunk_texts(text: str) -> list[str]:
    """Recreate retrieval text chunks for gateway provenance verification."""
    return split_text(text, max_chars=CHUNK_SIZE, overlap_chars=CHUNK_OVERLAP)


def make_chunks(document_id: str, document: ParsedPDF) -> list[_Chunk]:
    chunks: list[_Chunk] = []
    active_section: str | None = None
    for page in document.pages:
        text = normalize_text(page.text)
        if not text:
            continue
        page_section = active_section
        for chunk_index, (start, end) in enumerate(_split_spans(text, CHUNK_SIZE, CHUNK_OVERLAP)):
            excerpt = text[start:end].strip()
            chunk_section, page_section = _section_for_span(text, start, end, page_section)
            token_source = f"{chunk_section} {excerpt}" if chunk_section else excerpt
            chunks.append(
                _Chunk(
                    evidence_id=f"{document_id}:p{page.page_number}:c{chunk_index}",
                    document_id=document_id,
                    page_number=page.page_number,
                    text=excerpt,
                    tokens=_tokens(token_source),
                    section=chunk_section,
                )
            )
        active_section = page_section
    for visual in document.visuals:
        text = "\n".join(
            part for part in (
                f"PDF visual {visual.visual_id} ({visual.kind})",
                f"Caption: {visual.caption}" if visual.caption else "",
                f"Visual OCR: {visual.ocr_text}" if visual.ocr_text else "",
                f"Nearby text: {visual.surrounding_text}" if visual.surrounding_text else "",
            ) if part
        ).strip()
        if text:
            chunks.append(
                _Chunk(
                    evidence_id=f"{document_id}:p{visual.page_number}:visual:{visual.visual_id}",
                    document_id=document_id,
                    page_number=visual.page_number,
                    text=text,
                    tokens=_tokens(text),
                    visual_id=visual.visual_id,
                )
            )
    return chunks


def retrieve_many(
    documents: Sequence[tuple[str, ParsedPDF]],
    query: str,
    *,
    limit: int = MAX_EVIDENCE_ITEMS,
    max_chars: int = MAX_EVIDENCE_CHARS,
) -> list[Evidence]:
    """Rank chunks lexically across one or more documents; return no evidence without a match."""
    query_terms = set(_tokens(query))
    if not query_terms or not documents:
        return []
    chunks: list[_Chunk] = []
    seen_doc_ids: set[str] = set()
    for document_id, document in documents:
        if document_id in seen_doc_ids:
            continue
        seen_doc_ids.add(document_id)
        chunks.extend(make_chunks(document_id, document))
    if not chunks:
        return []

    document_frequency: Counter[str] = Counter()
    term_frequencies: list[Counter[str]] = []
    for chunk in chunks:
        frequencies = Counter(chunk.tokens)
        term_frequencies.append(frequencies)
        document_frequency.update(set(frequencies))

    average_length = sum(len(chunk.tokens) for chunk in chunks) / len(chunks) or 1.0
    scored: list[tuple[float, int]] = []
    for index, chunk in enumerate(chunks):
        frequencies = term_frequencies[index]
        length = len(chunk.tokens)
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            count = document_frequency[term]
            inverse_frequency = math.log(1 + (len(chunks) - count + 0.5) / (count + 0.5))
            denominator = frequency + 1.2 * (1 - 0.75 + 0.75 * length / average_length)
            score += inverse_frequency * frequency * 2.2 / denominator
        if score > 0:
            scored.append((score, index))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results: list[Evidence] = []
    remaining_chars = max_chars
    for score, index in scored:
        chunk = chunks[index]
        if remaining_chars <= 0 or len(results) >= limit:
            break
        text = truncate_at_boundary(chunk.text, remaining_chars)
        if not text:
            break
        results.append(
            Evidence(
                evidence_id=chunk.evidence_id,
                document_id=chunk.document_id,
                page_number=chunk.page_number,
                text=text,
                score=score,
                visual_id=chunk.visual_id,
                section=chunk.section,
            )
        )
        remaining_chars -= len(text)
    return results


def retrieve(
    document_id: str,
    document: ParsedPDF,
    query: str,
    *,
    limit: int = MAX_EVIDENCE_ITEMS,
    max_chars: int = MAX_EVIDENCE_CHARS,
) -> list[Evidence]:
    """Rank chunks lexically within one document; return no evidence unless a term matches."""
    return retrieve_many([(document_id, document)], query, limit=limit, max_chars=max_chars)
