"""Private application-managed storage for uploaded PDFs and extracted text."""

from __future__ import annotations

import json
import base64
import math
import re
import os
import shutil
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from core.document_ai.pdf import ParsedPDF, ParsedVisual


class StoredDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    filename: str
    page_count: int
    created_at: datetime


class StoredPDF(BaseModel):
    metadata: StoredDocument
    pages: list[str]
    extraction_methods: list[str] = Field(default_factory=list)
    ocr_confidences: list[float | None] = Field(default_factory=list)
    visuals: list[ParsedVisual] = Field(default_factory=list)
    pdf_metadata: dict[str, str] = Field(default_factory=dict)
    toc: list[tuple[int, str, int]] = Field(default_factory=list)
    heading_hints: list[list[str]] = Field(default_factory=list)


class DocumentNotFound(Exception):
    """The requested opaque document ID is not present in the data root."""


class StorageLimitExceeded(Exception):
    """The configured local storage or document-count limit has been reached."""


class DocumentStorage:
    def __init__(self, root: Path, max_storage_bytes: int, max_documents: int) -> None:
        self.root = root
        self.max_storage_bytes = max_storage_bytes
        self.max_documents = max_documents
        self._write_lock = threading.Lock()

    def _ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.root.is_symlink() or not self.root.is_dir():
            raise RuntimeError("The configured document data directory must be a real directory")
        os.chmod(self.root, 0o700)

    def create(self, filename: str | None, content: bytes, parsed: ParsedPDF) -> StoredDocument:
        self._ensure_root()
        document_id = uuid4()
        display_name = _display_filename(filename)
        metadata = StoredDocument(
            document_id=document_id,
            filename=display_name,
            page_count=parsed.page_count,
            created_at=datetime.now(UTC),
        )
        metadata_bytes = metadata.model_dump_json().encode("utf-8")
        pages_bytes = json.dumps([page.text for page in parsed.pages], ensure_ascii=False).encode(
            "utf-8"
        )
        extraction_bytes = json.dumps(
            [
                {
                    "method": page.extraction_method,
                    "ocr_confidence": page.ocr_confidence,
                }
                for page in parsed.pages
            ]
        ).encode("utf-8")
        visuals_bytes = json.dumps(
            [
                {
                    "visual_id": visual.visual_id,
                    "page_number": visual.page_number,
                    "bbox": visual.bbox,
                    "kind": visual.kind,
                    "image_png": base64.b64encode(visual.image_png).decode("ascii"),
                    "caption": visual.caption,
                    "surrounding_text": visual.surrounding_text,
                    "ocr_text": visual.ocr_text,
                }
                for visual in parsed.visuals
            ],
            ensure_ascii=False,
        ).encode("utf-8")
        has_structure_hints = bool(
            parsed.metadata.get("title")
            or parsed.toc
            or any(page.heading_hints for page in parsed.pages)
        )
        structure_hints_bytes = (
            json.dumps(
                {
                    "pdf_metadata": parsed.metadata,
                    "toc": [list(entry) for entry in parsed.toc],
                    "heading_hints": [list(page.heading_hints) for page in parsed.pages],
                },
                ensure_ascii=False,
            ).encode("utf-8")
            if has_structure_hints
            else b""
        )
        with self._write_lock:
            used_bytes, document_count = self._current_usage()
            required_bytes = (
                len(content)
                + len(metadata_bytes)
                + len(pages_bytes)
                + len(extraction_bytes)
                + len(visuals_bytes)
                + len(structure_hints_bytes)
            )
            if (
                document_count >= self.max_documents
                or used_bytes + required_bytes > self.max_storage_bytes
            ):
                raise StorageLimitExceeded

            temporary_dir = Path(tempfile.mkdtemp(prefix=".upload-", dir=self.root))
            os.chmod(temporary_dir, 0o700)
            try:
                source_name = "source.pdf" if b"%PDF-" in content[:1024] else "source.image"
                _write_private(temporary_dir / source_name, content)
                _write_private(temporary_dir / "metadata.json", metadata_bytes)
                _write_private(temporary_dir / "pages.json", pages_bytes)
                _write_private(temporary_dir / "extraction.json", extraction_bytes)
                _write_private(temporary_dir / "visuals.json", visuals_bytes)
                if structure_hints_bytes:
                    _write_private(temporary_dir / "structure-hints.json", structure_hints_bytes)
                os.rename(temporary_dir, self._document_dir(document_id))
            except Exception:
                shutil.rmtree(temporary_dir, ignore_errors=True)
                raise
        return metadata

    def get(self, document_id: UUID) -> StoredPDF:
        self._ensure_root()
        directory = self._document_dir(document_id)
        if directory.is_symlink() or not directory.is_dir():
            raise DocumentNotFound
        try:
            metadata_path = directory / "metadata.json"
            pages_path = directory / "pages.json"
            extraction_path = directory / "extraction.json"
            visuals_path = directory / "visuals.json"
            hints_path = directory / "structure-hints.json"
            if (
                metadata_path.is_symlink()
                or pages_path.is_symlink()
                or extraction_path.is_symlink()
                or visuals_path.is_symlink()
                or hints_path.is_symlink()
            ):
                raise DocumentNotFound
            metadata = StoredDocument.model_validate_json(metadata_path.read_bytes())
            pages = json.loads(pages_path.read_text(encoding="utf-8"))
            extraction = (
                json.loads(extraction_path.read_text(encoding="utf-8"))
                if extraction_path.exists()
                else [{"method": "text", "ocr_confidence": None} for _ in pages]
            )
            raw_visuals = json.loads(visuals_path.read_text(encoding="utf-8")) if visuals_path.exists() else []
            if metadata.document_id != document_id or not isinstance(pages, list):
                raise DocumentNotFound
            if not isinstance(extraction, list) or len(extraction) != len(pages):
                raise DocumentNotFound
            if not isinstance(raw_visuals, list) or len(raw_visuals) > 48:
                raise DocumentNotFound
            if len(pages) != metadata.page_count or not all(
                isinstance(page, str) for page in pages
            ):
                raise DocumentNotFound
            if any(
                not isinstance(item, dict)
                or item.get("method") not in {"text", "ocr"}
                or (
                    item.get("ocr_confidence") is not None
                    and (
                        not isinstance(item["ocr_confidence"], (int, float))
                        or isinstance(item["ocr_confidence"], bool)
                        or not 0 <= item["ocr_confidence"] <= 1
                    )
                )
                for item in extraction
            ):
                raise DocumentNotFound
            raw_hints = (
                json.loads(hints_path.read_text(encoding="utf-8"))
                if hints_path.exists()
                else {}
            )
            pdf_metadata = (
                {
                    k: v
                    for k, v in raw_hints.get("pdf_metadata", {}).items()
                    if isinstance(k, str) and isinstance(v, str)
                }
                if isinstance(raw_hints, dict) and isinstance(raw_hints.get("pdf_metadata"), dict)
                else {}
            )
            toc = (
                [
                    (int(entry[0]), str(entry[1]), int(entry[2]))
                    for entry in raw_hints.get("toc", [])
                    if isinstance(entry, list) and len(entry) == 3
                ]
                if isinstance(raw_hints, dict) and isinstance(raw_hints.get("toc"), list)
                else []
            )
            heading_hints = (
                [
                    [str(h) for h in page_hints if isinstance(h, str)]
                    for page_hints in raw_hints.get("heading_hints", [])
                    if isinstance(page_hints, list)
                ]
                if isinstance(raw_hints, dict) and isinstance(raw_hints.get("heading_hints"), list)
                else [[] for _ in pages]
            )
            if len(heading_hints) != len(pages):
                heading_hints = [[] for _ in pages]
            return StoredPDF(
                metadata=metadata,
                pages=pages,
                extraction_methods=[item["method"] for item in extraction],
                ocr_confidences=[item["ocr_confidence"] for item in extraction],
                visuals=[_stored_visual(item) for item in raw_visuals],
                pdf_metadata=pdf_metadata,
                toc=toc,
                heading_hints=heading_hints,
            )
        except (OSError, ValueError, TypeError):
            raise DocumentNotFound from None

    def list(self) -> list[StoredDocument]:
        self._ensure_root()
        documents: list[StoredDocument] = []
        for directory in self.root.iterdir():
            if directory.name.startswith(".") or directory.is_symlink() or not directory.is_dir():
                continue
            try:
                document_id = UUID(directory.name)
                documents.append(self.get(document_id).metadata)
            except (ValueError, DocumentNotFound):
                continue
        return sorted(documents, key=lambda item: item.created_at, reverse=True)

    def delete(self, document_id: UUID) -> None:
        self._ensure_root()
        with self._write_lock:
            directory = self._document_dir(document_id)
            if directory.is_symlink() or not directory.is_dir():
                raise DocumentNotFound
            shutil.rmtree(directory)

    def _document_dir(self, document_id: UUID) -> Path:
        return self.root / str(document_id)

    def _current_usage(self) -> tuple[int, int]:
        used_bytes = 0
        document_count = 0
        for directory in self.root.iterdir():
            if directory.is_symlink() or not directory.is_dir():
                continue
            try:
                UUID(directory.name)
                document_count += 1
            except ValueError:
                pass
            for path in directory.iterdir():
                if path.is_file() and not path.is_symlink():
                    used_bytes += path.stat().st_size
        return used_bytes, document_count


def _display_filename(filename: str | None) -> str:
    candidate = (filename or "document.pdf").replace("\\", "/").split("/")[-1]
    safe = "".join(char for char in candidate if ord(char) >= 32 and ord(char) != 127)
    safe = safe.strip(" .")[:180]
    return safe or "document.pdf"


def _write_private(path: Path, content: bytes) -> None:
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _stored_visual(item: object) -> ParsedVisual:
    if not isinstance(item, dict):
        raise DocumentNotFound
    encoded = item.get("image_png")
    try:
        image = base64.b64decode(encoded, validate=True) if isinstance(encoded, str) and encoded else b""
        visual = ParsedVisual(
            visual_id=item["visual_id"], page_number=item["page_number"],
            bbox=tuple(item["bbox"]), kind=item["kind"], image_png=image,
            caption=item.get("caption", ""), surrounding_text=item.get("surrounding_text", ""),
            ocr_text=item.get("ocr_text", ""),
        )
    except (KeyError, TypeError, ValueError):
        raise DocumentNotFound from None
    if (
        not re.fullmatch(r"p[1-9][0-9]*-v[1-9][0-9]*", visual.visual_id)
        or not 1 <= visual.page_number <= 500
        or len(visual.bbox) != 4
        or any(not math.isfinite(value) for value in visual.bbox)
        or visual.bbox[2] <= visual.bbox[0]
        or visual.bbox[3] <= visual.bbox[1]
        or visual.kind not in {"embedded_image", "vector_diagram"}
        or len(visual.image_png) > 6 * 1024 * 1024
        or any(not isinstance(value, str) for value in (visual.caption, visual.surrounding_text, visual.ocr_text))
    ):
        raise DocumentNotFound
    return visual
