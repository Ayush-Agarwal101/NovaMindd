"""Trusted fixed worker for extracting text from untrusted PDFs and images."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_INPUT_BYTES = 25 * 1024 * 1024
MAX_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_PAGES = 500
MAX_RENDERED_BYTES = 16 * 1024 * 1024
MAX_OCR_TSV_BYTES = 4 * 1024 * 1024
OCR_TIMEOUT_SECONDS = 20


def main() -> int:
    content = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(content) > MAX_INPUT_BYTES:
        return _emit_error("request_too_large")
    filetype = _filetype(content)
    if filetype is None:
        return _emit_error("unsupported_document")

    try:
        import pymupdf

        document = pymupdf.open(stream=content, filetype=filetype)
    except Exception:
        return _emit_error("extraction_failed")

    try:
        if filetype == "pdf" and document.needs_pass:
            return _emit_error("unsupported_document")
        if document.page_count < 1:
            return _emit_error("unsupported_document")
        if document.page_count > MAX_PAGES:
            return _emit_error("page_limit_exceeded")
        pages: list[dict[str, object]] = []
        has_text = False
        for index in range(document.page_count):
            page = document.load_page(index)
            text = page.get_text("text").strip()
            method = "text"
            confidence: float | None = None
            if not text:
                try:
                    text, confidence = _ocr_page(page, pymupdf)
                except FileNotFoundError:
                    return _emit_error("ocr_unavailable")
                except subprocess.TimeoutExpired:
                    return _emit_error("ocr_timeout")
                except (subprocess.CalledProcessError, ValueError, OSError):
                    return _emit_error("ocr_failed")
                method = "ocr"
            has_text |= bool(text)
            pages.append(
                {
                    "page_number": index + 1,
                    "text": text,
                    "extraction_method": method,
                    "ocr_confidence": confidence,
                }
            )
        if not has_text:
            return _emit_error("no_extractable_text")
        output = json.dumps(
            {"page_count": document.page_count, "pages": pages}, ensure_ascii=False
        ).encode("utf-8")
        if len(output) > MAX_OUTPUT_BYTES:
            return _emit_error("extraction_output_limit_exceeded")
        sys.stdout.buffer.write(output)
        return 0
    except Exception:
        return _emit_error("extraction_failed")
    finally:
        document.close()


def _filetype(content: bytes) -> str | None:
    if len(content) < 8:
        return None
    if b"%PDF-" in content[:1024]:
        return "pdf"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if content.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if content.startswith((b"II*\x00", b"MM\x00*")):
        return "tiff"
    return None


def _ocr_page(page: object, pymupdf: object) -> tuple[str, float | None]:
    # Fixed local CPU OCR binary. Bubblewrap supplies resource and network limits.
    if not any(
        Path(path).is_file()
        for path in (
            "/usr/share/tesseract-ocr/5/tessdata/eng.traineddata",
            "/usr/share/tesseract-ocr/4.00/tessdata/eng.traineddata",
            "/usr/share/tessdata/eng.traineddata",
        )
    ):
        raise FileNotFoundError("English Tesseract data is unavailable")
    bounds = page.rect
    if (
        not math.isfinite(bounds.width)
        or not math.isfinite(bounds.height)
        or bounds.width <= 0
        or bounds.height <= 0
        or bounds.width * 1.5 > 4000
        or bounds.height * 1.5 > 4000
    ):
        raise ValueError("page dimensions exceed OCR bound")
    rendered = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
    if rendered.width > 4000 or rendered.height > 4000:
        raise ValueError("render dimensions exceed OCR bound")
    image = rendered.tobytes("png")
    if len(image) > MAX_RENDERED_BYTES:
        raise ValueError("rendered page exceeds OCR bound")
    with tempfile.TemporaryFile(dir="/tmp") as output:
        subprocess.run(
            ["/usr/bin/tesseract", "stdin", "stdout", "-l", "eng", "--psm", "6", "tsv"],
            input=image,
            stdout=output,
            stderr=subprocess.DEVNULL,
            timeout=OCR_TIMEOUT_SECONDS,
            check=True,
            env={"OMP_THREAD_LIMIT": "1", "HOME": "/tmp"},
        )
        if output.tell() > MAX_OCR_TSV_BYTES:
            raise ValueError("OCR output exceeds bound")
        output.seek(0)
        tsv = output.read(MAX_OCR_TSV_BYTES + 1)
    rows = tsv.decode("utf-8", errors="replace").splitlines()[1:]
    words: list[str] = []
    confidences: list[float] = []
    for row in rows:
        columns = row.split("\t", 11)
        if len(columns) != 12 or not columns[11].strip():
            continue
        words.append(columns[11].strip())
        try:
            confidence = float(columns[10])
            if math.isfinite(confidence) and 0 <= confidence <= 100:
                confidences.append(confidence / 100.0)
        except ValueError:
            continue
    return " ".join(words).strip(), (
        round(statistics.mean(confidences), 4) if confidences else None
    )


def _emit_error(code: str) -> int:
    sys.stdout.write(json.dumps({"error": code}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
