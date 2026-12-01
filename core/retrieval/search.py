"""Page-aware chunking and BM25-style lexical retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.document_ai.pdf import ParsedPDF

TOKEN_PATTERN = re.compile(r"[\w]+", re.UNICODE)
PARAGRAPH_BREAK = re.compile(r"\n(?:[ \t]*\n)+")
SENTENCE_BREAK = re.compile(r"[.!?…][\"'’”\])}]*\s+")
WORD_BREAK = re.compile(r"\s+")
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


@dataclass(frozen=True, slots=True)
class _Chunk:
    evidence_id: str
    document_id: str
    page_number: int
    text: str
    tokens: tuple[str, ...]


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(
        token
        for match in TOKEN_PATTERN.findall(text)
        if (token := match.casefold()) not in STOPWORDS
    )


def _boundaries(pattern: re.Pattern[str], text: str, start: int, end: int) -> list[int]:
    return [start + match.end() for match in pattern.finditer(text[start:end])]


def _split_spans(text: str, max_chars: int, overlap_chars: int) -> list[tuple[int, int]]:
    """Split at paragraph, sentence, then word boundaries; retain word-safe overlap."""
    source = text.strip()
    if not source:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(source):
        hard_end = min(len(source), start + max_chars)
        if hard_end == len(source):
            end = hard_end
        else:
            paragraph_ends = _boundaries(PARAGRAPH_BREAK, source, start, hard_end)
            sentence_ends = _boundaries(SENTENCE_BREAK, source, start, hard_end)
            word_ends = _boundaries(WORD_BREAK, source, start, hard_end)
            preferred = [point for point in paragraph_ends if point > start]
            if not preferred:
                preferred = [point for point in sentence_ends if point > start]
            if not preferred:
                preferred = [point for point in word_ends if point > start]
            end = preferred[-1] if preferred else hard_end
        if end <= start:
            end = hard_end
        spans.append((start, end))
        if end >= len(source):
            break
        target = max(start + 1, end - overlap_chars)
        overlap_paragraph = [point for point in _boundaries(PARAGRAPH_BREAK, source, target, end)]
        overlap_sentence = [point for point in _boundaries(SENTENCE_BREAK, source, target, end)]
        overlap_word = [point for point in _boundaries(WORD_BREAK, source, target, end)]
        next_candidates = overlap_paragraph or overlap_sentence or overlap_word
        next_start = next_candidates[0] if next_candidates else end
        start = next_start if next_start > start else end
    return spans


def split_text(text: str, *, max_chars: int, overlap_chars: int = 0) -> list[str]:
    """Return bounded text chunks with readable boundaries and optional overlap."""
    if max_chars < 1 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size")
    source = text.strip()
    return [
        source[start:end].strip() for start, end in _split_spans(source, max_chars, overlap_chars)
    ]


def page_chunk_texts(text: str) -> list[str]:
    """Recreate retrieval text chunks for gateway provenance verification."""
    return split_text(text, max_chars=CHUNK_SIZE, overlap_chars=CHUNK_OVERLAP)


def make_chunks(document_id: str, document: ParsedPDF) -> list[_Chunk]:
    chunks: list[_Chunk] = []
    for page in document.pages:
        text = page.text.strip()
        if not text:
            continue
        for chunk_index, excerpt in enumerate(page_chunk_texts(text)):
            chunks.append(
                _Chunk(
                    evidence_id=f"{document_id}:p{page.page_number}:c{chunk_index}",
                    document_id=document_id,
                    page_number=page.page_number,
                    text=excerpt,
                    tokens=_tokens(excerpt),
                )
            )
    return chunks


def retrieve(
    document_id: str,
    document: ParsedPDF,
    query: str,
    *,
    limit: int = MAX_EVIDENCE_ITEMS,
    max_chars: int = MAX_EVIDENCE_CHARS,
) -> list[Evidence]:
    """Rank chunks lexically; return no evidence unless at least one term matches."""

    query_terms = set(_tokens(query))
    if not query_terms:
        return []
    chunks = make_chunks(document_id, document)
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
        text = chunk.text[:remaining_chars]
        results.append(
            Evidence(
                evidence_id=chunk.evidence_id,
                document_id=chunk.document_id,
                page_number=chunk.page_number,
                text=text,
                score=score,
            )
        )
        remaining_chars -= len(text)
    return results
