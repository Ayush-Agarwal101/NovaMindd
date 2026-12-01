from __future__ import annotations

import asyncio
import json

import pytest

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from core.document_ai.pdf import ParsedPage, ParsedPDF
from core.document_ai.summary import SummaryError, summarize_document
from core.retrieval.search import retrieve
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
