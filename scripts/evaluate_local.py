"""Run end-to-end local Ollama and retrieval evaluation on generated documents."""

from __future__ import annotations

import asyncio
import json
import resource
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import pymupdf

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from apps.api.sovereign_api.storage import DocumentStorage
from core.document_ai.pdf import ParsedPage, ParsedPDF
from core.document_ai.sandboxed_pdf import SandboxedPDFParser
from core.inference.provider import OllamaProvider
from core.retrieval.search import retrieve

MODEL = "qwen2.5:3b"
TOKEN = "local-evaluation-session-" + "x" * 32
ORIGIN = "http://127.0.0.1:5173"
PAGES = (
    "PUMP MAINTENANCE PROCEDURE. Asset Pump A-17. Lubricate the drive-end bearing with "
    "NLGI-2 grease every 45 operating days. Record the date and technician in the maintenance log.",
    "GENERATOR FUEL QUALITY. Sample the standby generator fuel tank monthly and test for "
    "water contamination. If water is present, isolate the tank and notify the supervisor.",
    "PRESSURE RELIEF VALVE RESET. Before resetting valve RV-204, isolate the process line, "
    "vent the trapped section, and verify zero pressure using the calibrated gauge.",
)
SCANNED_TEXT = (
    "GENERATOR FUEL QUALITY PROCEDURE. Sample the standby generator fuel tank monthly "
    "and test for water contamination. If water is present, isolate the tank and notify "
    "the supervisor."
)
CASES = (
    ("How often should the Pump A-17 bearing be lubricated?", 1, "45 operating days"),
    ("How frequently is standby generator fuel checked for water?", 2, "monthly"),
    ("What must be verified before resetting RV-204?", 3, "zero pressure"),
)


def _pdf_bytes() -> bytes:
    document = pymupdf.open()
    for index, text in enumerate(PAGES):
        page = document.new_page()
        if index == 1:
            page.insert_image(page.rect, stream=_scanned_png(SCANNED_TEXT))
        else:
            page.insert_textbox(pymupdf.Rect(72, 72, 540, 740), text, fontsize=11)
    result = document.tobytes()
    document.close()
    return result


def _scanned_png(text: str) -> bytes:
    source = pymupdf.open()
    page = source.new_page()
    page.insert_textbox(pymupdf.Rect(70, 80, 540, 700), text, fontsize=22)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
    result = pixmap.tobytes("png")
    source.close()
    return result


def _scanned_pdf_bytes(text: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_image(page.rect, stream=_scanned_png(text))
    result = document.tobytes()
    document.close()
    return result


def _gpu_memory_mib() -> int | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    try:
        value = subprocess.run(
            [executable, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            check=True,
            text=True,
            timeout=2,
        ).stdout.splitlines()[0]
        return int(value.strip())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _ollama_rss_mib() -> float | None:
    executable = shutil.which("ps")
    if not executable:
        return None
    try:
        listing = subprocess.run(
            [executable, "-eo", "comm=,rss="],
            capture_output=True,
            check=True,
            text=True,
            timeout=2,
        ).stdout
        rss_kib = sum(
            int(fields[1])
            for line in listing.splitlines()
            if len(fields := line.split()) == 2 and "ollama" in fields[0].casefold()
        )
        return round(rss_kib / 1024, 1) if rss_kib else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _ollama_status() -> str | None:
    executable = shutil.which("ollama")
    if not executable:
        return None
    try:
        return subprocess.run(
            [executable, "ps"], capture_output=True, check=True, text=True, timeout=3
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _reported_context_tokens(status: str | None) -> int | None:
    if not status:
        return None
    for line in status.splitlines():
        fields = line.split()
        if not fields or fields[0] != MODEL:
            continue
        for index, field in enumerate(fields[:-1]):
            if field in {"GPU", "CPU"}:
                try:
                    return int(fields[index + 1])
                except ValueError:
                    return None
    return None


async def _sample_hardware(
    stop: asyncio.Event, samples: list[tuple[int | None, float | None]]
) -> None:
    while not stop.is_set():
        gpu, ollama_rss = await asyncio.gather(
            asyncio.to_thread(_gpu_memory_mib), asyncio.to_thread(_ollama_rss_mib)
        )
        samples.append((gpu, ollama_rss))
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.5)
        except TimeoutError:
            pass


async def _run() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sovereign-local-eval-") as temporary:
        settings = Settings(
            data_dir=Path(temporary) / "private-data",
            ollama_model=MODEL,
            inference_timeout_seconds=180,
        )
        provider = OllamaProvider(settings.ollama_base_url, settings.ollama_model, 180)
        app = create_app(settings, provider, api_token=TOKEN, pdf_parser=SandboxedPDFParser())
        storage = DocumentStorage(
            settings.data_dir, settings.max_storage_bytes, settings.max_documents
        )
        headers = {"Authorization": f"Bearer {TOKEN}", "Origin": ORIGIN}
        ollama_status_before = _ollama_status()
        gpu_before = _gpu_memory_mib()
        hardware_samples: list[tuple[int | None, float | None]] = []
        sampling_stop = asyncio.Event()
        sampler = asyncio.create_task(_sample_hardware(sampling_stop, hardware_samples))
        started = time.perf_counter()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            retrieval_ranks: list[int | None] = []
            answer_results: list[dict[str, Any]] = []
            inference_metrics: list[dict[str, Any] | None] = []
            document_reports: list[dict[str, Any]] = []
            answer_specs = (
                ("mixed-digital-scanned.pdf", _pdf_bytes(), CASES, "mixed"),
                (
                    "scanned-only.pdf",
                    _scanned_pdf_bytes(SCANNED_TEXT),
                    (
                        (
                            "How often is generator fuel tested for water contamination?",
                            1,
                            "monthly",
                        ),
                    ),
                    "scanned_only",
                ),
            )
            document_ids: dict[str, str] = {}
            for filename, content, cases, document_type in answer_specs:
                document_started = time.perf_counter()
                upload = await client.post(
                    "/api/documents",
                    headers=headers,
                    files={"file": (filename, content, "application/pdf")},
                )
                upload.raise_for_status()
                document_id = upload.json()["document_id"]
                document_ids[document_type] = document_id
                stored = storage.get(UUID(document_id))
                parsed = ParsedPDF(
                    page_count=stored.metadata.page_count,
                    pages=tuple(
                        ParsedPage(
                            page_number=index + 1,
                            text=text,
                            extraction_method=stored.extraction_methods[index],
                            ocr_confidence=stored.ocr_confidences[index],
                        )
                        for index, text in enumerate(stored.pages)
                    ),
                )
                document_reports.append(
                    {
                        "type": document_type,
                        "page_count": stored.metadata.page_count,
                        "extraction_methods": stored.extraction_methods,
                        "ocr_confidences": stored.ocr_confidences,
                        "upload_parse_seconds": round(time.perf_counter() - document_started, 3),
                    }
                )
                for question, expected_page, expected_phrase in cases:
                    ranked = retrieve(document_id, parsed, question)
                    rank = next(
                        (
                            index
                            for index, item in enumerate(ranked, start=1)
                            if item.page_number == expected_page
                            and expected_phrase.casefold() in item.text.casefold()
                        ),
                        None,
                    )
                    retrieval_ranks.append(rank)
                    response = await client.post(
                        f"/api/documents/{document_id}/questions",
                        headers=headers,
                        json={"question": question},
                    )
                    response.raise_for_status()
                    answer = response.json()
                    claims = answer.get("claims", [])
                    citation_pages = sorted(
                        {
                            citation["page_number"]
                            for claim in claims
                            for citation in claim["citations"]
                        }
                    )
                    joined_claims = " ".join(claim["text"] for claim in claims).casefold()
                    expected_terms = expected_phrase.casefold().split()
                    answer_results.append(
                        {
                            "document_type": document_type,
                            "question": question,
                            "status": answer["status"],
                            "expected_page": expected_page,
                            "citation_pages": citation_pages,
                            "claims": [claim["text"] for claim in claims],
                            "expected_terms_in_answer": all(
                                term in joined_claims for term in expected_terms
                            ),
                            "citation_page_correct": expected_page in citation_pages,
                            "extraction_method": parsed.pages[expected_page - 1].extraction_method,
                        }
                    )
                    metric = provider.last_metrics
                    inference_metrics.append(
                        None
                        if metric is None
                        else {
                            "wall_seconds": round(metric.wall_seconds, 3),
                            "load_seconds": metric.load_seconds,
                            "prompt_tokens": metric.prompt_tokens,
                            "generated_tokens": metric.generated_tokens,
                            "generation_seconds": metric.generation_seconds,
                            "tokens_per_second": metric.tokens_per_second,
                        }
                    )
            abstention_response = await client.post(
                f"/api/documents/{document_ids['mixed']}/questions",
                headers=headers,
                json={"question": "What is the manufacturer serial number for the site?"},
            )
            abstention_response.raise_for_status()
            abstention = abstention_response.json()

        sampling_stop.set()
        await sampler

        ranks = [rank for rank in retrieval_ranks if rank is not None]
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ollama_status_after = _ollama_status()
        measured = [item for item in inference_metrics if item is not None]
        generated_tokens = sum(item["generated_tokens"] or 0 for item in measured)
        generation_seconds = sum(item["generation_seconds"] or 0 for item in measured)
        return {
            "model": MODEL,
            "reported_context_tokens": _reported_context_tokens(ollama_status_before)
            or _reported_context_tokens(ollama_status_after),
            "provider": "local Ollama API, no fallback",
            "document_set": "generated mixed digital/scanned and scanned-only maintenance PDFs",
            "not_real_customer_documents": True,
            "upload_parse_retrieve_answer_seconds": round(time.perf_counter() - started, 3),
            "retrieval": {
                "queries": len(retrieval_ranks),
                "answered_queries": len(answer_results),
                "documents": document_reports,
                "recall_at_1": sum(rank == 1 for rank in retrieval_ranks) / len(retrieval_ranks),
                "recall_at_6": len(ranks) / len(retrieval_ranks),
                "mrr": sum(1 / rank for rank in ranks) / len(retrieval_ranks),
                "rank_by_query": retrieval_ranks,
            },
            "answers": answer_results,
            "insufficient_evidence": {
                "status": abstention["status"],
                "no_claims": abstention["claims"] == [],
            },
            "inference": inference_metrics,
            "aggregate_generation_tokens_per_second": (
                generated_tokens / generation_seconds if generation_seconds else None
            ),
            "process_peak_rss_mib": round(usage / 1024, 1),
            "ollama_named_process_rss_mib_peak_sampled": max(
                (rss for _, rss in hardware_samples if rss is not None), default=None
            ),
            "ollama_model_status_before": ollama_status_before,
            "ollama_model_status_after": ollama_status_after,
            "gpu_memory_mib_before": gpu_before,
            "gpu_memory_mib_peak_sampled": max(
                (gpu for gpu, _ in hardware_samples if gpu is not None), default=None
            ),
            "evaluation_caveat": (
                "Phrase matching and citation-page checks are automated proxies; manually review "
                "claim entailment and evaluate representative user documents before release."
            ),
        }


def main() -> None:
    result = asyncio.run(_run())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
