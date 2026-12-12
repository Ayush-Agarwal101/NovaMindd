from __future__ import annotations

import pymupdf
import pytest

from core.document_ai.pdf import PDFInputError, ParsedPDF, ParsedPage, parse_pdf
from core.retrieval.search import _split_spans, make_chunks, normalize_text, retrieve, split_text
from tests.helpers import make_pdf
from core.document_ai.pdf_sandbox_worker import _contained, _visual_regions


def test_pdf_parser_preserves_one_based_page_attribution() -> None:
    parsed = parse_pdf(
        make_pdf(["Pump A inspection every 30 days.", "Pump B inspection every 90 days."])
    )

    assert parsed.page_count == 2
    assert [page.page_number for page in parsed.pages] == [1, 2]
    assert "Pump A" in parsed.pages[0].text
    assert "Pump B" in parsed.pages[1].text


@pytest.mark.parametrize(
    ("content", "expected_code"),
    [
        (b"not a pdf", "unsupported_document"),
        (make_pdf([""]), "no_extractable_text"),
    ],
)
def test_pdf_parser_rejects_unsupported_or_textless_inputs(
    content: bytes, expected_code: str
) -> None:
    with pytest.raises(PDFInputError) as exc_info:
        parse_pdf(content)
    assert exc_info.value.code == expected_code


def test_pdf_parser_enforces_page_limit() -> None:
    with pytest.raises(PDFInputError, match="page limit") as exc_info:
        parse_pdf(make_pdf(["One", "Two"]), max_pages=1)
    assert exc_info.value.code == "page_limit_exceeded"


def test_lexical_retrieval_returns_page_references_and_no_zero_match() -> None:
    parsed = parse_pdf(
        make_pdf(["Pump A inspection interval is thirty days.", "Valve B pressure is 12 bar."])
    )

    evidence = retrieve("doc-1", parsed, "Pump A inspection interval")
    assert evidence
    assert evidence[0].page_number == 1
    assert evidence[0].evidence_id.startswith("doc-1:p1:")
    assert retrieve("doc-1", parsed, "quantum entanglement") == []


def test_recursive_chunks_end_at_readable_boundaries_and_keep_page_attribution() -> None:
    sentence = "The intake valve must close before the pressure test begins."
    page_text = "\n\n".join([sentence] * 12)
    spans = _split_spans(page_text, max_chars=180, overlap_chars=24)
    for start, end in spans:
        assert start == 0 or not (page_text[start - 1].isalnum() and page_text[start].isalnum())
        assert end == len(page_text) or not (
            page_text[end - 1].isalnum() and page_text[end].isalnum()
        )

    chunks = split_text(page_text, max_chars=180, overlap_chars=24)
    assert len(chunks) > 1
    assert all(chunk.endswith(".") for chunk in chunks[:-1])

    parsed = parse_pdf(make_pdf([page_text, "Page two states the vibration limit is 4 mm/s."]))
    evidence = make_chunks("doc-2", parsed)
    assert evidence[0].page_number == 1
    assert evidence[-1].page_number == 2
    assert all("intake valve" in item.text or "vibration limit" in item.text for item in evidence)


def test_pdf_visual_extractor_keeps_image_regions_and_separates_overlapping_labels() -> None:
    document = pymupdf.open()
    page = document.new_page(width=500, height=500)
    page.insert_text((40, 35), "Quarterly downtime chart")
    for index in range(18):
        x = 90 + index * 12
        page.draw_line((x, 110), (x, 350 - (index % 5) * 20))
    page.insert_text((130, 210), "42%", fontsize=12)
    extracted = _visual_regions(page, 1, pymupdf)
    assert extracted
    vector = next(item for item in extracted if item["kind"] == "vector_diagram")
    assert vector["visual_id"] == "p1-v1"
    assert vector["bbox"][0] <= 90 and vector["bbox"][2] >= 294
    assert isinstance(vector["image_png"], bytes) and vector["image_png"].startswith(b"\x89PNG")
    blocks = page.get_text("blocks")
    chart_label = next(block for block in blocks if "42%" in block[4])
    caption = next(block for block in blocks if "Quarterly" in block[4])
    assert _contained(chart_label[:4], tuple(vector["bbox"]))
    assert not _contained(caption[:4], tuple(vector["bbox"]))
    document.close()


def test_split_text_normalizes_and_never_splits_words_across_chunks() -> None:
    raw = (
        "1.1 Safety Overview\r\n"
        "Inspect the\u00a0confi-\nguration and calibra-\ntion\u00ad parameters before startup.   "
        "Verify pressure sensors, thermal interlocks, and emergency shutdown valves.\n\n"
        "1.2 Maintenance Schedule\n"
        "Technicians must log every inspection interval in the local maintenance ledger without omitting serial numbers."
    )
    normalized = normalize_text(raw)
    assert "configuration" in normalized
    assert "calibration" in normalized

    chunks = split_text(raw, max_chars=95, overlap_chars=24)
    assert len(chunks) >= 3
    # Every chunk starts and ends at whole words (no leading/trailing partial word split).
    words = set(normalized.split())
    for chunk in chunks:
        tokens = chunk.split()
        assert tokens[0] in words
        assert tokens[-1] in words
    # Section heading stays with its section rather than dangling at the end of the prior chunk.
    assert any(chunk.startswith("1.2 Maintenance Schedule") for chunk in chunks)


def test_split_text_falls_back_to_characters_only_for_unbroken_token() -> None:
    unbroken = "A" * 55
    chunks = split_text(unbroken, max_chars=20, overlap_chars=5)
    assert chunks == ["A" * 20, "A" * 20, "A" * 15]


def test_make_chunks_and_retrieve_preserve_section_and_word_safe_truncation() -> None:
    doc = ParsedPDF(
        page_count=3,
        pages=(
            ParsedPage(
                page_number=1,
                text=(
                    "## 1. Cooling Loop\n"
                    "Coolant circulation requires steady pressure across all primary manifolds."
                ),
            ),
            ParsedPage(
                page_number=2,
                text="Continued coolant monitoring prevents cavitation during peak turbine load.",
            ),
            ParsedPage(
                page_number=3,
                text=(
                    "## 2. Valve Calibration\n"
                    "Calibrate intake valve actuators quarterly."
                ),
            ),
        ),
    )
    chunks = make_chunks("doc-sec", doc)
    assert chunks[0].section == "1. Cooling Loop"
    assert chunks[0].page_number == 1
    assert chunks[0].evidence_id == "doc-sec:p1:c0"
    assert chunks[1].page_number == 2
    assert chunks[1].section == "1. Cooling Loop"
    assert chunks[2].page_number == 3
    assert chunks[2].section == "2. Valve Calibration"

    hits = retrieve("doc-sec", doc, "coolant pressure", max_chars=45)
    assert hits
    assert hits[0].section == "1. Cooling Loop"
    assert hits[0].document_id == "doc-sec"
    assert hits[0].page_number == 1
    # Truncation at max_chars=45 must not chop a word in half.
    assert chunks[0].text.startswith(hits[0].text)
    assert len(hits[0].text) <= 45
    assert hits[0].text.split()[-1] in chunks[0].text.split()


def test_normalize_text_preserves_legitimate_hyphenated_compounds() -> None:
    raw = (
        "Use state-of-the-art diagnostics for long-term reliability and "
        "evidence-based maintenance.\n"
        "Line-wrapped docu-\nmentation still rejoins cleanly."
    )
    normalized = normalize_text(raw)
    assert "state-of-the-art" in normalized
    assert "long-term" in normalized
    assert "evidence-based" in normalized
    assert "documentation" in normalized
