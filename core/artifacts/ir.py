"""Versioned artifact schemas and deterministic evidence-reference validation."""

from __future__ import annotations

from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


class EvidenceReference(Protocol):
    evidence_id: str


class EvidenceSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heading: str = Field(min_length=1, max_length=160)
    text: str = Field(min_length=1, max_length=4000)
    evidence_ids: list[str] = Field(min_length=1, max_length=6)


class DocxArtifactIR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    format: Literal["docx"]
    title: str = Field(min_length=1, max_length=160)
    sections: list[EvidenceSection] = Field(min_length=1, max_length=20)


class WorkbookRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cells: list[Annotated[str, Field(min_length=1, max_length=1000)]] = Field(
        min_length=1, max_length=20
    )
    evidence_ids: list[str] = Field(min_length=1, max_length=6)


class WorkbookSheet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=31)
    columns: list[Annotated[str, Field(min_length=1, max_length=100)]] = Field(
        min_length=1, max_length=20
    )
    rows: list[WorkbookRow] = Field(min_length=1, max_length=500)


class XlsxArtifactIR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    format: Literal["xlsx"]
    title: str = Field(min_length=1, max_length=160)
    sheets: list[WorkbookSheet] = Field(min_length=1, max_length=10)


class PresentationBullet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=1000)
    evidence_ids: list[str] = Field(min_length=1, max_length=6)


class PresentationSlide(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=160)
    bullets: list[PresentationBullet] = Field(min_length=1, max_length=8)


class PptxArtifactIR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    format: Literal["pptx"]
    title: str = Field(min_length=1, max_length=160)
    slides: list[PresentationSlide] = Field(min_length=1, max_length=30)


ArtifactIR = DocxArtifactIR | XlsxArtifactIR | PptxArtifactIR
ARTIFACT_MODELS = {"docx": DocxArtifactIR, "xlsx": XlsxArtifactIR, "pptx": PptxArtifactIR}


def validate_citations(artifact: ArtifactIR, evidence: list[EvidenceReference]) -> None:
    available = {item.evidence_id for item in evidence}
    if isinstance(artifact, DocxArtifactIR):
        groups = [section.evidence_ids for section in artifact.sections]
    elif isinstance(artifact, XlsxArtifactIR):
        groups = [row.evidence_ids for sheet in artifact.sheets for row in sheet.rows]
        if any(
            len(row.cells) != len(sheet.columns) for sheet in artifact.sheets for row in sheet.rows
        ):
            raise ValueError("spreadsheet row does not match its columns")
    else:
        groups = [bullet.evidence_ids for slide in artifact.slides for bullet in slide.bullets]
    if any(not set(references) <= available for references in groups):
        raise ValueError("artifact references evidence not returned by the registered tool")
