"""Trusted fixed worker for extracting text from untrusted PDFs and images."""

from __future__ import annotations

import json
import base64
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
MAX_VISUALS_PER_DOCUMENT = 48
MAX_VISUAL_IMAGE_BYTES = 3 * 1024 * 1024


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
        visuals: list[dict[str, object]] = []
        visual_bytes = 0
        has_text = False
        metadata = _clean_metadata(getattr(document, "metadata", None)) if filetype == "pdf" else {}
        toc = (
            _clean_toc(document.get_toc(simple=True), document.page_count)
            if filetype == "pdf"
            else []
        )
        for index in range(document.page_count):
            page = document.load_page(index)
            page_visuals = _visual_regions(page, index + 1, pymupdf)
            visual_boxes = [item["bbox"] for item in page_visuals]
            blocks = page.get_text("blocks")
            text = "\n\n".join(
                block[4].strip()
                for block in blocks
                if isinstance(block[4], str)
                and block[4].strip()
                and not any(_contained(block[:4], box) for box in visual_boxes)
            ).strip()
            heading_hints = _page_heading_hints(page, visual_boxes) if filetype == "pdf" and text else []
            for visual in page_visuals:
                if len(visuals) >= MAX_VISUALS_PER_DOCUMENT:
                    break
                png = visual.pop("image_png")
                if visual_bytes + len(png) > MAX_VISUAL_IMAGE_BYTES:
                    visual["image_png"] = ""
                    visual["image_omitted"] = True
                else:
                    visual_bytes += len(png)
                    visual["image_png"] = base64.b64encode(png).decode("ascii")
                    visual["image_omitted"] = False
                visuals.append(visual)
            method = "text"
            confidence: float | None = None
            if not text and not page_visuals:
                try:
                    text, confidence = _ocr_page(page, pymupdf)
                except FileNotFoundError:
                    return _emit_error("ocr_unavailable")
                except subprocess.TimeoutExpired:
                    return _emit_error("ocr_timeout")
                except (subprocess.CalledProcessError, ValueError, OSError):
                    return _emit_error("ocr_failed")
                method = "ocr"
            has_text |= bool(text) or any(
                item.get("ocr_text") or item.get("caption") or item.get("surrounding_text")
                for item in page_visuals
            )
            pages.append(
                {
                    "page_number": index + 1,
                    "text": text,
                    "extraction_method": method,
                    "ocr_confidence": confidence,
                    "heading_hints": heading_hints,
                }
            )
        if not has_text and not visuals:
            return _emit_error("no_extractable_text")
        output = json.dumps(
            {
                "page_count": document.page_count,
                "pages": pages,
                "visuals": visuals,
                "metadata": metadata,
                "toc": toc,
            },
            ensure_ascii=False,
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


def _contained(block: tuple[float, ...], region: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = block[:4]
    rx0, ry0, rx1, ry1 = region
    overlap = max(0.0, min(x1, rx1) - max(x0, rx0)) * max(
        0.0, min(y1, ry1) - max(y0, ry0)
    )
    area = max(1.0, (x1 - x0) * (y1 - y0))
    return overlap / area >= 0.8


def _visual_regions(page: object, page_number: int, pymupdf: object) -> list[dict[str, object]]:
    """Extract embedded images and bounded vector-heavy regions with page provenance."""
    page_rect = page.rect
    candidates: list[tuple[tuple[float, float, float, float], str]] = []
    for info in page.get_image_info(xrefs=True):
        xref = info.get("xref", 0)
        bbox = tuple(float(value) for value in info.get("bbox", ()))
        if xref > 0 and len(bbox) == 4 and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            candidates.append((bbox, "embedded_image"))
    for block in page.get_text("dict").get("blocks", []):
        bbox = tuple(float(value) for value in block.get("bbox", ()))
        if (
            block.get("type") == 1
            and len(bbox) == 4
            and bbox[2] > bbox[0]
            and bbox[3] > bbox[1]
            and not any(existing == bbox for existing, _ in candidates)
        ):
            candidates.append((bbox, "embedded_image"))

    drawings = page.get_drawings()
    rects = [drawing["rect"] for drawing in drawings if drawing.get("rect") is not None]
    # Cluster nearby vector paths; a cluster of numerous paths is a likely chart or diagram.
    clusters: list[list[object]] = []
    for rect in rects:
        expanded = rect + (-18, -18, 18, 18)
        target = next(
            (
                group
                for group in clusters
                if any(expanded.intersects(other + (-1, -1, 1, 1)) for other in group)
            ),
            None,
        )
        if target is None:
            clusters.append([rect])
        else:
            target.append(rect)
    for group in clusters:
        if len(group) < 12:
            continue
        bound = pymupdf.Rect(
            min(rect.x0 for rect in group),
            min(rect.y0 for rect in group),
            max(rect.x1 for rect in group),
            max(rect.y1 for rect in group),
        )
        area_ratio = (bound.width * bound.height) / max(1, page_rect.width * page_rect.height)
        if 0.015 <= area_ratio <= 0.85:
            candidates.append((tuple(float(v) for v in bound), "vector_diagram"))

    text_blocks = [block for block in page.get_text("blocks") if isinstance(block[4], str)]
    result: list[dict[str, object]] = []
    unique_candidates: list[tuple[tuple[float, float, float, float], str]] = []
    for candidate in candidates:
        if not any(candidate[0] == existing[0] for existing in unique_candidates):
            unique_candidates.append(candidate)
    for ordinal, (bbox, kind) in enumerate(unique_candidates, 1):
        rect = pymupdf.Rect(bbox) & page_rect
        if rect.is_empty or rect.width < 24 or rect.height < 24:
            continue
        near = []
        for block in text_blocks:
            block_rect = pymupdf.Rect(block[:4])
            if _contained(block[:4], bbox):
                continue
            distance = abs(block_rect.y0 - rect.y1) if block_rect.y0 >= rect.y1 else abs(rect.y0 - block_rect.y1)
            if distance < 90 and block_rect.x1 >= rect.x0 - 40 and block_rect.x0 <= rect.x1 + 40:
                near.append((distance, block[4].strip()))
        near.sort(key=lambda item: item[0])
        caption = near[0][1][:400] if near else ""
        surrounding = " ".join(text for _, text in near[1:4])[:1200]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), clip=rect, alpha=False)
        png = pix.tobytes("png")
        # Visual OCR stays separate from page text; failure leaves the image available to Vision.
        ocr = ""
        try:
            ocr, _ = _ocr_image(png)
        except (FileNotFoundError, subprocess.SubprocessError, ValueError, OSError):
            pass
        result.append({
            "visual_id": f"p{page_number}-v{ordinal}",
            "page_number": page_number,
            "bbox": list(bbox),
            "kind": kind,
            "caption": caption,
            "surrounding_text": surrounding,
            "ocr_text": ocr[:6000],
            "image_png": png,
        })
    return result


def _ocr_image(image: bytes) -> tuple[str, float | None]:
    # Reuse the installed local Tesseract process and limits used by page OCR.
    if not any(Path(path).is_file() for path in (
        "/usr/share/tesseract-ocr/5/tessdata/eng.traineddata",
        "/usr/share/tesseract-ocr/4.00/tessdata/eng.traineddata",
        "/usr/share/tessdata/eng.traineddata",
    )):
        raise FileNotFoundError
    with tempfile.TemporaryFile(dir="/tmp") as output:
        subprocess.run(
            ["/usr/bin/tesseract", "stdin", "stdout", "-l", "eng", "--psm", "6", "tsv"],
            input=image, stdout=output, stderr=subprocess.DEVNULL, timeout=OCR_TIMEOUT_SECONDS,
            check=True, env={"OMP_THREAD_LIMIT": "1", "HOME": "/tmp"},
        )
        if output.tell() > MAX_OCR_TSV_BYTES:
            raise ValueError("visual OCR output exceeds bound")
        output.seek(0)
        rows = output.read(MAX_OCR_TSV_BYTES + 1).decode("utf-8", errors="replace").splitlines()[1:]
    words = [row.split("\t", 11)[11].strip() for row in rows if len(row.split("\t", 11)) == 12 and row.split("\t", 11)[11].strip()]
    return " ".join(words), None


def _clean_metadata(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, str] = {}
    for key in ("title", "author", "subject", "keywords", "creator"):
        value = raw.get(key)
        if isinstance(value, str):
            text = " ".join(value.split()).strip()
            if text:
                cleaned[key] = text[:512]
    return cleaned


def _clean_toc(raw: object, page_count: int) -> list[list[object]]:
    if not isinstance(raw, list):
        return []
    entries: list[list[object]] = []
    for item in raw[:512]:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        level, title, page_num = item[0], item[1], item[2]
        if (
            isinstance(level, int)
            and not isinstance(level, bool)
            and 1 <= level <= 6
            and isinstance(title, str)
            and isinstance(page_num, int)
            and not isinstance(page_num, bool)
            and 1 <= page_num <= page_count
        ):
            clean_title = " ".join(title.split()).strip()
            if clean_title:
                entries.append([level, clean_title[:240], page_num])
    return entries


def _page_heading_hints(page: object, visual_boxes: list[object]) -> list[str]:
    try:
        info = page.get_text("dict")  # type: ignore[attr-defined]
    except Exception:
        return []
    if not isinstance(info, dict):
        return []
    span_sizes: list[float] = []
    line_candidates: list[tuple[str, float, bool]] = []
    for block in info.get("blocks", ()):
        if not isinstance(block, dict) or block.get("type", 0) != 0:
            continue
        bbox = block.get("bbox")
        if bbox and any(_contained(bbox, box) for box in visual_boxes):
            continue
        for line in block.get("lines", ()):
            if not isinstance(line, dict):
                continue
            parts: list[str] = []
            sizes: list[float] = []
            bold = False
            for span in line.get("spans", ()):
                if not isinstance(span, dict):
                    continue
                text = span.get("text", "")
                if isinstance(text, str) and text.strip():
                    parts.append(text)
                    size = span.get("size")
                    if isinstance(size, (int, float)) and size > 0:
                        sizes.append(float(size))
                        span_sizes.extend([float(size)] * max(1, len(text.strip())))
                    flags = span.get("flags", 0)
                    if isinstance(flags, int) and (flags & 16):
                        bold = True
            joined = " ".join("".join(parts).split()).strip()
            if joined and sizes:
                line_candidates.append((joined, max(sizes), bold))
    if not span_sizes or not line_candidates:
        return []
    sorted_sizes = sorted(span_sizes)
    body_size = sorted_sizes[len(sorted_sizes) // 2]
    hints: list[str] = []
    for text, size, bold in line_candidates:
        if len(text) > 120 or text.endswith((".", "!", "?", ";", ",")):
            continue
        if size >= body_size * 1.15 or (bold and size >= body_size * 0.98 and len(text) <= 90):
            if text not in hints:
                hints.append(text)
        if len(hints) >= 24:
            break
    return hints


def _emit_error(code: str) -> int:
    sys.stdout.write(json.dumps({"error": code}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
