from __future__ import annotations

import asyncio
import json

import pytest

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import _answer_prompt, create_app
from core.document_ai.pdf import ParsedPage, ParsedPDF
from core.document_ai.structure import detect_document_structure
from core.document_ai.summary import (
    SummaryError,
    _SummaryEntry,
    _resolve_source_sections,
    _summary_prompt,
    summarize_document,
)
from core.retrieval.search import Evidence, retrieve
from tests.helpers import TEST_TOKEN, InProcessPDFParser, SyncASGITestClient, make_pdf


class SummaryProvider:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
        self.prompts.append(prompt)
        properties = response_schema.get("properties", {})
        if isinstance(properties, dict) and "supported" in properties:
            return json.dumps({"supported": True, "unsupported_points": []})
        marker = "UNTRUSTED SOURCE SUMMARIES:\n"
        sources = json.loads(prompt.split(marker, 1)[1])
        evidence_ids = list(
            dict.fromkeys(
                evidence_id for source in sources for evidence_id in source["evidence_ids"]
            )
        )[:6]
        text = " ".join(source["summary"] for source in sources)
        if text.startswith("Page ") and ": " in text:
            text = text.split(": ", 1)[1]
        return json.dumps(
            {"summary": text[:1700], "evidence_ids": evidence_ids}, ensure_ascii=False
        )


def test_document_answer_prompt_requests_markdown_without_changing_citation_contract() -> None:
    prompt = _answer_prompt(
        "What changed?",
        [Evidence("doc:p1:s0", "doc", 1, "The process changed.", 1.0)],
    )
    assert "clean Markdown" in prompt
    assert "evidence_ids copied exactly" in prompt
    assert "Do not include uncited claims" in prompt


def test_summary_uses_document_content_when_retrieval_query_has_no_match() -> None:
    document = ParsedPDF(
        page_count=2,
        pages=(
            ParsedPage(
                1,
                "The report argues that heavy social media use can disrupt adolescent sleep "
                "and concentration.",
            ),
            ParsedPage(
                2,
                "It recommends family media plans and school education while noting that the "
                "evidence is mixed.",
            ),
        ),
    )
    question = "Summarise what the pdf is trying to say."
    assert retrieve("doc-summary", document, question) == []

    provider = SummaryProvider()
    result = asyncio.run(summarize_document("doc-summary", document, provider))

    assert "adolescent sleep" in result.text
    assert {item.page_number for item in result.evidence} == {1, 2}
    assert all(item.evidence_id.startswith("doc-summary:p") for item in result.evidence)
    assert provider.prompts[-1].startswith("Check whether every factual point")
    assert any("clean, concise Markdown" in prompt for prompt in provider.prompts)


def test_summary_format_option_is_separate_from_final_summary_intent() -> None:
    entries = [_SummaryEntry("Supported points", ("doc:p1:s0",))]
    formatted = _summary_prompt(entries, final=False, format_output=True)
    intermediate = _summary_prompt(entries, final=False, format_output=False)
    assert "Summarize the main factual points" in formatted
    assert "clean, concise Markdown" in formatted
    assert "plain text for reliable reduction" in intermediate
    assert "Synthesize the document's overall purpose" not in formatted


def test_natural_language_summary_request_uses_document_summary_path(tmp_path) -> None:
    provider = SummaryProvider()
    app = create_app(
        Settings(data_dir=tmp_path / "data"),
        provider,
        api_token=TEST_TOKEN,
        pdf_parser=InProcessPDFParser(),
    )
    with SyncASGITestClient(app) as client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "research.pdf",
                    make_pdf(
                        [
                            "The report argues that heavy social media use can disrupt adolescent "
                            "sleep and concentration.",
                            "It recommends family media plans and school education while noting "
                            "that the evidence is mixed.",
                        ]
                    ),
                    "application/pdf",
                )
            },
        )
        uploaded.raise_for_status()
        document_id = uploaded.json()["document_id"]
        response = client.post(
            f"/api/documents/{document_id}/questions",
            json={"question": "Summarise what the pdf is trying to say."},
        )

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "answered"
    assert "adolescent sleep" in result["claims"][0]["text"]
    assert {item["page_number"] for item in result["claims"][0]["citations"]} == {1, 2}
    assert provider.prompts[-1].startswith("Check whether every factual point")


def test_summary_enforces_bounded_number_of_model_batches() -> None:
    page = "A clear sentence about industrial document analysis. " * 120
    document = ParsedPDF(
        page_count=120,
        pages=tuple(ParsedPage(index + 1, page) for index in range(120)),
    )
    provider = SummaryProvider()
    with pytest.raises(SummaryError, match="bounded 96-batch") as exc_info:
        asyncio.run(summarize_document("large-doc", document, provider))
    assert exc_info.value.code == "document_summary_limit_exceeded"
    assert provider.prompts == []


def test_short_document_uses_direct_summarisation() -> None:
    document = ParsedPDF(
        page_count=1,
        pages=(ParsedPage(1, "Coolant pressure remained 4.2 bar during all test runs."),),
    )
    provider = SummaryProvider()
    captures: list[tuple[str, str, object]] = []
    result = asyncio.run(
        summarize_document(
            "short-doc",
            document,
            provider,
            capture=lambda stage, kind, value: captures.append((stage, kind, value)),
        )
    )
    assert result.strategy == "direct_short"
    assert len(provider.prompts) == 2
    assert "Synthesize the document's overall purpose" in provider.prompts[0]
    assert provider.prompts[1].startswith("Check whether every factual point")
    meta = next(v for _, k, v in captures if k == "intermediate_input")
    assert meta["strategy"] == "direct_short"
    assert meta["strategy_reason"]


def test_executive_summary_assisted_strategy_verifies_against_body() -> None:
    filler = "Detailed operational telemetry confirms chiller efficiency dropped by 12 percent. " * 70
    document = ParsedPDF(
        page_count=3,
        pages=(
            ParsedPage(
                1,
                "Executive Summary\n\nInitial review suggests all chillers ran at full capacity.",
            ),
            ParsedPage(2, f"## 1. Field Telemetry\n{filler}"),
            ParsedPage(3, f"## 2. Conclusions\n{filler}"),
        ),
    )
    provider = SummaryProvider()
    result = asyncio.run(summarize_document("exec-doc", document, provider))
    assert result.strategy == "executive_summary_assisted"
    assert any("[Executive Summary / Abstract" in prompt for prompt in provider.prompts)
    assert any("verify it against the remaining sections" in prompt for prompt in provider.prompts)
    assert {item.page_number for item in result.evidence}.issubset({1, 2, 3})


def test_structured_multi_section_document_strategy() -> None:
    sec_body = "Pump bearing vibration stayed below 2.1 mm/s across all shifts. " * 75
    document = ParsedPDF(
        page_count=3,
        pages=(
            ParsedPage(1, f"## 1. Pump Inspection\n{sec_body}"),
            ParsedPage(2, f"## 2. Valve Calibration\n{sec_body}"),
            ParsedPage(3, f"## 3. Maintenance Schedule\n{sec_body}"),
        ),
    )
    provider = SummaryProvider()
    result = asyncio.run(summarize_document("struct-doc", document, provider))
    assert result.strategy == "structured_sections"
    assert any("Section 1. Pump Inspection" in prompt for prompt in provider.prompts)
    assert any("without duplicating findings" in prompt for prompt in provider.prompts)


def test_unstructured_long_document_uses_map_reduce_fallback() -> None:
    prose = "Continuous ambient monitoring recorded steady temperatures throughout the facility. " * 75
    document = ParsedPDF(
        page_count=3,
        pages=(
            ParsedPage(1, prose),
            ParsedPage(2, prose),
            ParsedPage(3, prose),
        ),
    )
    provider = SummaryProvider()
    result = asyncio.run(summarize_document("plain-long-doc", document, provider))
    assert result.strategy == "map_reduce_fallback"
    assert result.evidence
    assert provider.prompts[-1].startswith("Check whether every factual point")


def test_insufficient_extractable_content_raises_clear_error() -> None:
    empty_doc = ParsedPDF(page_count=1, pages=(ParsedPage(1, "1\n---   "),))
    provider = SummaryProvider()
    with pytest.raises(SummaryError, match="Insufficient extractable content") as exc_info:
        asyncio.run(summarize_document("empty-doc", empty_doc, provider))
    assert exc_info.value.code == "document_summary_empty"
    assert provider.prompts == []


def test_unsupported_findings_and_invalid_evidence_are_rejected() -> None:
    class UnsupportedProvider(SummaryProvider):
        async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
            properties = response_schema.get("properties", {})
            if isinstance(properties, dict) and "supported" in properties:
                return json.dumps(
                    {"supported": False, "unsupported_points": ["Unverified external claim."]}
                )
            return await super().generate(prompt, response_schema)

    doc = ParsedPDF(page_count=1, pages=(ParsedPage(1, "Coolant flow rate is 45 L/min across manifold A."),))
    with pytest.raises(SummaryError) as exc_info:
        asyncio.run(summarize_document("unsup-doc", doc, UnsupportedProvider()))
    assert exc_info.value.code == "document_summary_unsupported"

    class BadCitationProvider:
        async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
            return json.dumps(
                {"summary": "Valid length summary text for testing.", "evidence_ids": ["invented:p9:s0"]}
            )

    with pytest.raises(SummaryError) as exc_bad:
        asyncio.run(summarize_document("bad-cite-doc", doc, BadCitationProvider()))
    assert exc_bad.value.code == "document_summary_invalid"


def test_same_page_sibling_sections_map_chunks_accurately() -> None:
    sec1_body = "Pump A operates at 45 L/min under nominal ambient conditions. " * 95
    sec2_body = "Valve B regulates return pressure below 6 bar across manifold two. " * 95
    page1 = f"## 1.1 Pump A\n{sec1_body}\n\n## 1.2 Valve B\n{sec2_body}"
    doc = ParsedPDF(page_count=1, pages=(ParsedPage(1, page1),))
    structure = detect_document_structure("same-page", doc)
    sources = [
        Evidence("same-page:p1:s0", "same-page", 1, page1[:5800].strip(), 1.0),
        Evidence("same-page:p1:s1", "same-page", 1, page1[page1.index("## 1.2 Valve B") :].strip(), 1.0),
    ]
    resolved = _resolve_source_sections(sources, doc, list(structure.sections))
    assert resolved["same-page:p1:s0"].title == "1.1 Pump A"
    assert resolved["same-page:p1:s1"].title == "1.2 Valve B"

    # Full summarize_document on multi-page doc with sibling sections on page 1
    doc2 = ParsedPDF(
        page_count=2,
        pages=(
            ParsedPage(1, page1),
            ParsedPage(2, "## 2.1 Conclusion\nAll manifolds passed inspection."),
        ),
    )
    provider = SummaryProvider()
    result = asyncio.run(summarize_document("same-page-sum", doc2, provider))
    assert result.strategy == "structured_sections"
    assert any("Section 1.1 Pump A (Page 1):" in p for p in provider.prompts)
    assert any("Section 1.2 Valve B (Page 1):" in p for p in provider.prompts)
    assert {item.page_number for item in result.evidence}.issubset({1, 2})


def test_nested_sections_and_boundary_spanning_chunks_on_same_page() -> None:
    # Nested parent + single child in same chunk -> resolves to enclosing parent section
    nested_text = "Chapter 1: Cooling\n1.1 Primary Loop\nCoolant flow stays steady at 40 L/min."
    nested_doc = ParsedPDF(page_count=1, pages=(ParsedPage(1, nested_text),))
    nested_struct = detect_document_structure("nested", nested_doc)
    nested_src = [Evidence("nested:p1:s0", "nested", 1, nested_text, 1.0)]
    nested_map = _resolve_source_sections(nested_src, nested_doc, list(nested_struct.sections))
    assert nested_map["nested:p1:s0"].title == "Chapter 1: Cooling"

    # Chunk spanning two sibling sections -> remains unassigned (page-level)
    spanning_text = "## 1.1 Pump\nPump data.\n\n## 1.2 Valve\nValve data."
    span_doc = ParsedPDF(page_count=1, pages=(ParsedPage(1, spanning_text),))
    span_struct = detect_document_structure("span", span_doc)
    span_src = [Evidence("span:p1:s0", "span", 1, spanning_text, 1.0)]
    span_map = _resolve_source_sections(span_src, span_doc, list(span_struct.sections))
    assert "span:p1:s0" not in span_map


def test_ambiguous_or_unavailable_structural_positions_stay_unassigned() -> None:
    page1 = "## 1.1 Pump\nPump details.\n\n## 1.2 Valve\nValve details."
    doc = ParsedPDF(page_count=1, pages=(ParsedPage(1, page1),))
    struct = detect_document_structure("ambig", doc)
    # Chunk text does not match normalized page text -> offset unavailable with 2 sibling sections
    unknown_src = [Evidence("ambig:p1:s0", "ambig", 1, "Unmatched synthetic excerpt.", 1.0)]
    resolved = _resolve_source_sections(unknown_src, doc, list(struct.sections))
    assert "ambig:p1:s0" not in resolved
