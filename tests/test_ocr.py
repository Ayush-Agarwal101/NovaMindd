from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from apps.api.sovereign_api.storage import DocumentStorage
from core.document_ai import pdf_sandbox_worker
from core.document_ai.pdf import ParsedPage, ParsedPDF, PDFInputError
from core.document_ai.sandboxed_pdf import SandboxedPDFParser


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"%PDF-1.7\n", "pdf"),
        (b"\x89PNG\r\n\x1a\nrest", "png"),
        (b"\xff\xd8\xffrest123", "jpeg"),
        (b"II*\x00rest123", "tiff"),
        (b"plain text", None),
    ],
)
def test_fixed_document_format_detection(content: bytes, expected: str | None) -> None:
    assert pdf_sandbox_worker._filetype(content) == expected


def test_ocr_runs_a_fixed_bounded_local_command_and_returns_confidence(monkeypatch) -> None:
    monkeypatch.setattr(Path, "is_file", lambda _self: True)
    page = pymupdf.open().new_page()
    tsv = (
        b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop"
        b"\twidth\theight\tconf\ttext\n"
        b"5\t1\t1\t1\t1\t1\t10\t10\t50\t12\t92\tPump\n"
    )
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((command, kwargs))
        kwargs["stdout"].write(tsv)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pdf_sandbox_worker.subprocess, "run", fake_run)
    text, confidence = pdf_sandbox_worker._ocr_page(page, pymupdf)
    page.parent.close()

    assert text == "Pump"
    assert confidence == 0.92
    command, options = calls[0]
    assert command == ["/usr/bin/tesseract", "stdin", "stdout", "-l", "eng", "--psm", "6", "tsv"]
    assert "shell" not in options
    assert options["timeout"] == pdf_sandbox_worker.OCR_TIMEOUT_SECONDS
    assert options["env"] == {"OMP_THREAD_LIMIT": "1", "HOME": "/tmp"}


def test_ocr_missing_language_data_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(Path, "is_file", lambda _self: False)
    with pytest.raises(FileNotFoundError):
        pdf_sandbox_worker._ocr_page(object(), pymupdf)


def test_parser_maps_missing_ocr_runtime_to_explicit_error(monkeypatch) -> None:
    parser = SandboxedPDFParser()

    async def missing_ocr(_operation: str, _content: bytes) -> bytes:
        return json.dumps({"error": "ocr_unavailable"}).encode()

    monkeypatch.setattr(parser.runner, "run", missing_ocr)
    with pytest.raises(PDFInputError) as error:
        asyncio.run(parser.parse(b"%PDF-1.7 test", 10))
    assert error.value.code == "ocr_unavailable"


def test_parser_validates_and_storage_preserves_ocr_page_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    parser = SandboxedPDFParser()

    async def parsed_ocr(_operation: str, _content: bytes) -> bytes:
        return json.dumps(
            {
                "page_count": 1,
                "pages": [
                    {
                        "page_number": 1,
                        "text": "Scanned pressure limit is 12 bar.",
                        "extraction_method": "ocr",
                        "ocr_confidence": 0.91,
                    }
                ],
            }
        ).encode()

    monkeypatch.setattr(parser.runner, "run", parsed_ocr)
    parsed = asyncio.run(parser.parse(b"%PDF-1.7 test", 10))
    assert parsed.pages == (ParsedPage(1, "Scanned pressure limit is 12 bar.", "ocr", 0.91),)
    storage = DocumentStorage(tmp_path / "private", 1024 * 1024, 10)
    metadata = storage.create("scan.pdf", b"%PDF-1.7 test", ParsedPDF(1, parsed.pages))
    stored = storage.get(metadata.document_id)
    assert stored.pages == ["Scanned pressure limit is 12 bar."]
    assert stored.extraction_methods == ["ocr"]
    assert stored.ocr_confidences == [0.91]
