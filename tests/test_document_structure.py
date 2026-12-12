from __future__ import annotations

import pymupdf

from core.document_ai.pdf import ParsedPDF, ParsedPage, parse_pdf
from core.document_ai.structure import detect_document_structure
from core.retrieval.search import make_chunks


def test_structured_document_with_hierarchy_and_special_roles() -> None:
    doc = ParsedPDF(
        page_count=4,
        metadata={"title": "Thermal Operations Manual", "author": "Engineering Team"},
        pages=(
            ParsedPage(
                page_number=1,
                text=(
                    "Executive Summary\n\n"
                    "This manual defines safe operating limits during extreme heat.\n\n"
                    "Chapter 1: Cooling Infrastructure\n\n"
                    "1.1 Primary Loop\n"
                    "Inspect coolant pumps daily and verify flow meters."
                ),
            ),
            ParsedPage(
                page_number=2,
                text=(
                    "1.2 Secondary Sensors\n"
                    "Calibrate thermal interlocks every quarter.\n\n"
                    "Main Conclusions\n\n"
                    "Proactive scheduling prevents unscheduled shutdowns."
                ),
            ),
            ParsedPage(
                page_number=3,
                text=(
                    "Recommendations\n\n"
                    "Install redundant chillers before summer.\n\n"
                    "Appendix A: Sensor Specs\n\n"
                    "PT100 probes rated to 150 C."
                ),
            ),
            ParsedPage(
                page_number=4,
                text="References\n\nISO 7243 Thermal Ergonomics Standard.",
            ),
        ),
    )
    chunks = make_chunks("doc-struct", doc)
    structure = detect_document_structure("doc-struct", doc, chunks)

    assert structure.title == "Thermal Operations Manual"
    assert structure.metadata["author"] == "Engineering Team"
    assert structure.has_explicit_structure is True
    roles = [section.role for section in structure.sections]
    assert roles == [
        "executive_summary",
        "chapter",
        "subsection",
        "subsection",
        "conclusion",
        "recommendations",
        "appendix",
        "references",
    ]
    chapter = next(s for s in structure.sections if s.role == "chapter")
    sub_1 = next(s for s in structure.sections if s.title == "1.1 Primary Loop")
    sub_2 = next(s for s in structure.sections if s.title == "1.2 Secondary Sensors")
    assert sub_1.parent_id == chapter.section_id
    assert sub_2.parent_id == chapter.section_id
    assert chapter.page_start == 1 and chapter.page_end == 2
    assert all(section.confidence == "reliable" for section in structure.sections)

    mapped_chunk_ids = [cid for s in structure.sections for cid in s.chunk_ids]
    assert set(mapped_chunk_ids) == {chunk.evidence_id for chunk in chunks}


def test_document_with_pdf_outline_and_text_table_of_contents() -> None:
    # 1) PDF with real PyMuPDF outline TOC + formatting
    pdf_doc = pymupdf.open()
    p1 = pdf_doc.new_page()
    p1.insert_text((72, 72), "Annual Safety Report", fontsize=18)
    p1.insert_text((72, 110), "Abstract", fontsize=14)
    p1.insert_text((72, 130), "Summary of plant safety metrics.", fontsize=11)
    p2 = pdf_doc.new_page()
    p2.insert_text((72, 72), "1. Incident Metrics", fontsize=14)
    p2.insert_text((72, 95), "Zero lost-time incidents recorded.", fontsize=11)
    pdf_doc.set_metadata({"title": "Annual Safety Report"})
    pdf_doc.set_toc([[1, "Abstract", 1], [1, "1. Incident Metrics", 2]])
    raw_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    parsed = parse_pdf(raw_bytes)
    structure = detect_document_structure("doc-pdf-toc", parsed)
    assert structure.title == "Annual Safety Report"
    assert len(structure.table_of_contents) == 2
    assert structure.table_of_contents[0].source == "pdf_outline"
    assert any(s.detection_method == "pdf_toc" and s.confidence == "reliable" for s in structure.sections)

    # 2) Text-only Table of Contents fallback
    text_toc_doc = ParsedPDF(
        page_count=3,
        pages=(
            ParsedPage(
                page_number=1,
                text=(
                    "Table of Contents\n"
                    "1. Overview .............. 2\n"
                    "2. Findings .............. 3"
                ),
            ),
            ParsedPage(page_number=2, text="1. Overview\nBackground context."),
            ParsedPage(page_number=3, text="2. Findings\nDetailed measurements."),
        ),
    )
    text_structure = detect_document_structure("doc-text-toc", text_toc_doc)
    assert len(text_structure.table_of_contents) == 2
    assert all(entry.source == "text_toc" for entry in text_structure.table_of_contents)


def test_document_without_headings_avoids_invented_hierarchy() -> None:
    doc = ParsedPDF(
        page_count=2,
        pages=(
            ParsedPage(
                page_number=1,
                text=(
                    "The pump operated continuously for fourteen hours during the baseline run. "
                    "Ambient temperatures remained stable throughout the morning shift.\n\n"
                    "Operators recorded normal pressure readings on every manifold."
                ),
            ),
            ParsedPage(
                page_number=2,
                text=(
                    "Afternoon telemetry showed a slight increase in return line temperature. "
                    "No corrective intervention was required before shutdown."
                ),
            ),
        ),
    )
    chunks = make_chunks("doc-plain", doc)
    structure = detect_document_structure("doc-plain", doc, chunks)

    assert structure.has_explicit_structure is False
    assert len(structure.sections) == 1
    body = structure.sections[0]
    assert body.role == "body"
    assert body.parent_id is None
    assert body.page_start == 1
    assert body.page_end == 2
    assert body.paragraph_count == 3
    assert body.detection_method == "fallback"
    assert body.confidence == "heuristic"
    assert set(body.chunk_ids) == {chunk.evidence_id for chunk in chunks}


def test_multipage_section_and_chunk_mapping() -> None:
    doc = ParsedPDF(
        page_count=3,
        pages=(
            ParsedPage(page_number=1, text="## 1. Operations\nPage one operational notes."),
            ParsedPage(page_number=2, text="Page two continuation of operations notes."),
            ParsedPage(page_number=3, text="## 2. Closure\nFinal sign-off checklist."),
        ),
    )
    chunks = make_chunks("doc-multi", doc)
    structure = detect_document_structure("doc-multi", doc, chunks)

    assert len(structure.sections) == 2
    sec1, sec2 = structure.sections
    assert sec1.page_start == 1 and sec1.page_end == 2
    assert sec1.chunk_ids == ("doc-multi:p1:c0", "doc-multi:p2:c0")
    assert sec2.page_start == 3 and sec2.page_end == 3
    assert sec2.chunk_ids == ("doc-multi:p3:c0",)


def test_ocr_document_detection_without_formatting_metadata() -> None:
    # Structured OCR text
    ocr_structured = ParsedPDF(
        page_count=2,
        pages=(
            ParsedPage(
                page_number=1,
                text="Executive Summary\n\nScanned audit report confirms compliance.",
                extraction_method="ocr",
                ocr_confidence=0.91,
            ),
            ParsedPage(
                page_number=2,
                text="Conclusions\n\nAll quarterly checks passed.",
                extraction_method="ocr",
                ocr_confidence=0.89,
            ),
        ),
    )
    structure = detect_document_structure("doc-ocr", ocr_structured)
    assert structure.metadata["extraction_methods"] == "ocr"
    assert structure.has_explicit_structure is True
    assert [s.role for s in structure.sections] == ["executive_summary", "conclusion"]

    # Noisy/plain OCR text without headings should fall back cleanly
    ocr_plain = ParsedPDF(
        page_count=1,
        pages=(
            ParsedPage(
                page_number=1,
                text="X9\n12.4\nThe valve was inspected at 10:00 and found operational.",
                extraction_method="ocr",
                ocr_confidence=0.62,
            ),
        ),
    )
    plain_struct = detect_document_structure("doc-ocr-plain", ocr_plain)
    assert plain_struct.has_explicit_structure is False
    assert plain_struct.sections[0].detection_method == "fallback"


def test_filters_running_headers_and_ambiguous_lines() -> None:
    header = "Managing Extreme Heat in Mid-Sized Manufacturing"
    doc = ParsedPDF(
        page_count=3,
        pages=(
            ParsedPage(
                page_number=1,
                text=(
                    f"{header}\n1\n\n"
                    "## 1. Heat Risk\n"
                    "1. Inspect the pressure gauge before every shift and log anomalies.\n"
                    "Workers should hydrate regularly."
                ),
            ),
            ParsedPage(
                page_number=2,
                text=(
                    f"{header}\n2\n\n"
                    "Continuous monitoring reduces downtime."
                ),
            ),
            ParsedPage(
                page_number=3,
                text=(
                    f"{header}\n3\n\n"
                    "## 2. Recovery\n"
                    "Cool-down areas must stay below 24 C."
                ),
            ),
        ),
    )
    structure = detect_document_structure("doc-ambig", doc)
    titles = [s.title for s in structure.sections]
    assert header not in titles
    assert "1" not in titles and "2" not in titles and "3" not in titles
    assert not any("Inspect the pressure gauge" in t for t in titles)
    assert titles == ["1. Heat Risk", "2. Recovery"]
