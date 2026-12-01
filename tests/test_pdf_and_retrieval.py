from __future__ import annotations

import pytest

from core.document_ai.pdf import PDFInputError, parse_pdf
from core.retrieval.search import _split_spans, make_chunks, retrieve, split_text
from tests.helpers import make_pdf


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
