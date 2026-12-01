from __future__ import annotations

from io import BytesIO
from uuid import uuid4

import fitz
import pytest
from docx import Document
from docx.oxml.ns import qn
from openpyxl import load_workbook
from pptx import Presentation

from core.artifacts.ir import DocxArtifactIR, PptxArtifactIR, XlsxArtifactIR
from core.artifacts.renderer import (
    render_document,
    render_presentation,
    render_report_document,
    render_report_pdf,
    render_workbook,
    validate_rendered,
)
from core.artifacts.storage import ArtifactLimitExceeded, ArtifactStore


@pytest.mark.parametrize("extension", ["docx", "xlsx", "pptx"])
def test_rendered_artifact_opens_and_contains_page_provenance(extension: str) -> None:
    evidence_pages = {"e1": 3}
    if extension == "docx":
        data = render_document(
            DocxArtifactIR(
                format="docx",
                title="Maintenance brief",
                sections=[
                    {
                        "heading": "Interval",
                        "text": "Inspect every 30 days.",
                        "evidence_ids": ["e1"],
                    }
                ],
            ),
            evidence_pages,
        )
        document = Document(BytesIO(data))
        assert any("Sources: pages 3" in paragraph.text for paragraph in document.paragraphs)
    elif extension == "xlsx":
        data = render_workbook(
            XlsxArtifactIR(
                format="xlsx",
                title="Maintenance data",
                sheets=[
                    {
                        "name": "Intervals",
                        "columns": ["Asset", "Interval"],
                        "rows": [{"cells": ["Pump A", "30 days"], "evidence_ids": ["e1"]}],
                    }
                ],
            ),
            evidence_pages,
        )
        workbook = load_workbook(BytesIO(data), read_only=True)
        try:
            assert list(workbook.active.values)[1] == ("Pump A", "30 days", "3")
        finally:
            workbook.close()
    else:
        data = render_presentation(
            PptxArtifactIR(
                format="pptx",
                title="Maintenance brief",
                slides=[
                    {
                        "title": "Intervals",
                        "bullets": [{"text": "Inspect every 30 days.", "evidence_ids": ["e1"]}],
                    }
                ],
            ),
            evidence_pages,
        )
        presentation = Presentation(BytesIO(data))
        assert "pages 3" in presentation.slides[1].placeholders[1].text
    validate_rendered(data, extension)


def test_spreadsheet_formula_text_is_rendered_as_a_literal() -> None:
    data = render_workbook(
        XlsxArtifactIR(
            format="xlsx",
            title="literal data",
            sheets=[
                {
                    "name": "Data",
                    "columns": ["Formula"],
                    "rows": [
                        {"cells": ['=HYPERLINK("https://evil.invalid")'], "evidence_ids": ["e1"]}
                    ],
                }
            ],
        ),
        {"e1": 1},
    )
    workbook = load_workbook(BytesIO(data), read_only=True, data_only=False)
    try:
        cell = workbook.active["A2"]
        assert cell.data_type == "s"
        assert cell.value.startswith("'=")
    finally:
        workbook.close()


def test_report_renderers_preserve_headings_tables_sources_and_limitations() -> None:
    report = (
        "Subject: Northstar Components\n\n"
        "## Executive Summary\nRevenue rose 12%.\n\n"
        "## Key Metrics\n| Metric | Value |\n| --- | --- |\n| Revenue | 12% |\n\n"
        "## Source References\nNorthstar Components FY2025, page 4\n\n"
        "## Limitations\nClaims are not independently verified."
    )
    docx_bytes = render_report_document("Financial results", report)
    docx = Document(BytesIO(docx_bytes))
    assert "Financial results" in docx.paragraphs[0].text
    docx_paragraphs = [paragraph.text for paragraph in docx.paragraphs]
    assert "Revenue rose 12%." in docx_paragraphs
    assert [[cell.text for cell in row.cells] for row in docx.tables[0].rows] == [
        ["Metric", "Value"],
        ["Revenue", "12%"],
    ]
    assert "page 4" in "\n".join(paragraph.text for paragraph in docx.paragraphs)
    docx_text = "\n".join(paragraph.text for paragraph in docx.paragraphs)
    assert "not independently verified" in docx_text
    assert "report:p4:c0" not in docx_text
    assert "SOVEREIGNAI" in docx.sections[0].header.paragraphs[0].text
    assert any(
        "PAGE" in field.get(qn("w:instr"), "")
        for field in docx.sections[0].footer._element.iter(qn("w:fldSimple"))
    )
    validate_rendered(docx_bytes, "docx")

    pdf_bytes = render_report_pdf("Financial results", report)
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
    validate_rendered(pdf_bytes, "pdf")
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = "\n".join(page.get_text() for page in pdf)
    pdf.close()
    assert "Revenue rose 12%." in text
    assert "Revenue" in text and "12%" in text
    assert "page 4" in text
    assert "not independently verified" in text
    assert "report:p4:c0" not in text
    assert "Page 1 of 1" in text


def test_artifact_store_is_private_and_detects_content_changes(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    document_id = uuid4()
    data = render_document(
        DocxArtifactIR(
            format="docx",
            title="Stored brief",
            sections=[{"heading": "Source", "text": "Brief text.", "evidence_ids": ["e1"]}],
        ),
        {"e1": 2},
    )
    record = store.create(
        document_id,
        "docx",
        data,
        {"source_document_id": str(document_id), "evidence": [{"page_number": 2}]},
    )
    directory = tmp_path / "artifacts" / str(record.artifact_id)
    assert directory.stat().st_mode & 0o077 == 0
    assert all(path.stat().st_mode & 0o077 == 0 for path in directory.iterdir())
    assert store.get(record.artifact_id)[1] == data
    (directory / record.filename).write_bytes(b"modified")
    with pytest.raises(FileNotFoundError):
        store.get(record.artifact_id)


def test_artifact_store_enforces_aggregate_and_count_bounds(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "limited", max_storage_bytes=8 * 1024 * 1024, max_artifacts=1)
    document_id = uuid4()
    data = render_document(
        DocxArtifactIR(
            format="docx",
            title="Stored brief",
            sections=[{"heading": "Source", "text": "Brief text.", "evidence_ids": ["e1"]}],
        ),
        {"e1": 2},
    )
    store.create(document_id, "docx", data, {"source_document_id": str(document_id)})
    with pytest.raises(ArtifactLimitExceeded):
        store.create(document_id, "docx", data, {"source_document_id": str(document_id)})
