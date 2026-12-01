"""Private application-managed storage for uploaded PDFs and extracted text."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from core.document_ai.pdf import ParsedPDF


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
        with self._write_lock:
            used_bytes, document_count = self._current_usage()
            required_bytes = (
                len(content) + len(metadata_bytes) + len(pages_bytes) + len(extraction_bytes)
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
            if (
                metadata_path.is_symlink()
                or pages_path.is_symlink()
                or extraction_path.is_symlink()
            ):
                raise DocumentNotFound
            metadata = StoredDocument.model_validate_json(metadata_path.read_bytes())
            pages = json.loads(pages_path.read_text(encoding="utf-8"))
            extraction = (
                json.loads(extraction_path.read_text(encoding="utf-8"))
                if extraction_path.exists()
                else [{"method": "text", "ocr_confidence": None} for _ in pages]
            )
            if metadata.document_id != document_id or not isinstance(pages, list):
                raise DocumentNotFound
            if not isinstance(extraction, list) or len(extraction) != len(pages):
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
            return StoredPDF(
                metadata=metadata,
                pages=pages,
                extraction_methods=[item["method"] for item in extraction],
                ocr_confidences=[item["ocr_confidence"] for item in extraction],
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
