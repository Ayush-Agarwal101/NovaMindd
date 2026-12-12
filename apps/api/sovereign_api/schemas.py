"""Typed API request and response contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from core.agents.orchestration import IndustrialReasoningDraft, IndustrialWorkflowStage
from core.coding.pipeline import CodingInputFile, CodingRequest, CodingResponse
from core.document_ai.vision import (
    JointVisionConflictResult,
    JointVisionFindingResult,
    JointVisionUnresolvedResult,
)
from core.inference.routing import ModelInferenceTrace, PipelineExecutionTrace


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=4000)
    capture_details: bool = False


class MultiDocumentQuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_ids: list[UUID] = Field(min_length=1, max_length=8)
    question: str = Field(min_length=3, max_length=4000)
    capture_details: bool = False


class PipelineModelSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    pipeline: Literal["document", "vision", "coding", "reasoning"]
    model_id: str | None = Field(default=None, min_length=1, max_length=128)


class ResourceSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["automatic", "manual"]
    manual_vram_budget_mib: int = Field(ge=512, le=131072)
    vram_reserve_mib: int = Field(ge=0, le=65536)


class NetworkPermissionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow_internet: bool
    allow_model_downloads: bool
    allow_python_package_install: bool


class ModelRemovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:/-]+$")


class ModelVerificationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:/-]+$")


class ModelRemovalApprovalResponse(BaseModel):
    approval_id: UUID
    model_id: str
    expires_in_seconds: int = Field(ge=1, le=300)


class VisionAnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    image_index: int = Field(ge=1, le=4)
    image_count: int = Field(ge=1, le=4)
    task_kind: Literal[
        "description", "visual_question", "diagram_interpretation", "chart_interpretation"
    ]
    source_ref: str
    model_id: str
    media_type: Literal["image/png"]
    grounding_status: Literal["model_output_unverified"]
    width: int = Field(ge=1, le=4096)
    height: int = Field(ge=1, le=4096)
    source_document_id: UUID | None
    page_number: int | None = Field(default=None, ge=1, le=500)
    description: str
    answer: str | None
    observations: list[dict[str, str | None]] = Field(max_length=20)
    ambiguities: list[str] = Field(max_length=10)
    model_trace: list[ModelInferenceTrace] = Field(default_factory=list, max_length=128)
    execution_id: str | None = None


class VisionAnalysisBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    results: list[VisionAnalysisResponse] = Field(min_length=1, max_length=4)
    model_trace: list[ModelInferenceTrace] = Field(default_factory=list, max_length=128)
    final_answer: str | None = Field(default=None, max_length=12000)
    images_analyzed: list[int] = Field(default_factory=list, max_length=4)
    images_used: list[int] = Field(default_factory=list, max_length=4)
    supporting_findings: list[JointVisionFindingResult] = Field(default_factory=list, max_length=20)
    conflicts: list[JointVisionConflictResult] = Field(default_factory=list, max_length=8)
    unresolved_information: list[JointVisionUnresolvedResult] = Field(
        default_factory=list, max_length=12
    )
    execution_id: str | None = None


class CodingTaskRequest(CodingRequest):
    input_files: list[CodingInputFile] = Field(default_factory=list, max_length=8)


class CodingTaskResponse(CodingResponse):
    pass


class CodingExecutionApprovalResponse(BaseModel):
    approval_id: UUID
    code_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    expires_in_seconds: int = Field(ge=1, le=300)


class ClaimDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(min_length=1, max_length=6)


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimDraft] = Field(max_length=12)


class Citation(BaseModel):
    evidence_id: str
    document_id: UUID
    document_name: str | None = None
    page_number: int = Field(ge=1)
    section: str | None = None
    excerpt: str


class AnswerClaim(BaseModel):
    text: str
    citations: list[Citation] = Field(min_length=1)


class AnswerResponse(BaseModel):
    status: Literal["answered", "insufficient_evidence"]
    claims: list[AnswerClaim]
    message: str | None = None
    model_trace: list[ModelInferenceTrace] = Field(default_factory=list, max_length=128)
    execution_id: str | None = None


class IndustrialWorkflowResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow_id: str
    status: Literal["completed"]
    document_id: UUID
    document_answer: AnswerResponse
    vision_result: VisionAnalysisResponse
    reasoning: IndustrialReasoningDraft
    reasoning_model_id: str
    coding_result: CodingTaskResponse
    stages: list[IndustrialWorkflowStage] = Field(min_length=4, max_length=4)
    inference_trace: list[ModelInferenceTrace] = Field(default_factory=list, max_length=128)
    execution_trace: list[PipelineExecutionTrace] = Field(default_factory=list, max_length=4)
    execution_id: str | None = None


class DocumentResponse(BaseModel):
    document_id: UUID
    filename: str
    page_count: int
    created_at: datetime
    ingestion_status: Literal["ready"] = "ready"


class ApprovalResponse(BaseModel):
    approval_id: UUID
    document_id: UUID
    filename: str
    expires_in_seconds: int = Field(ge=1, le=300)


class ArtifactPrepareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    objective: str = Field(min_length=3, max_length=2000)
    output_format: Literal["docx", "xlsx", "pptx"]


class WorkspaceExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=160)
    content: str = Field(min_length=1, max_length=120_000)
    output_format: Literal["pdf", "docx"]


class WorkspaceExportPreviewResponse(BaseModel):
    approval_id: UUID
    title: str
    output_format: Literal["pdf", "docx"]
    expires_in_seconds: int = Field(ge=1, le=300)


class DiagnosticsSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    retention_hours: Literal[24, 168]


class DetailedCaptureSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["off", "next", "always"]


class ArtifactWorkflowStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(min_length=1, max_length=32)
    purpose: str = Field(min_length=3, max_length=160)
    tool_id: Literal["document.search"]
    query: str = Field(min_length=3, max_length=1000)
    evidence_ids: list[str] = Field(max_length=2)


class ArtifactPreviewResponse(BaseModel):
    approval_id: UUID
    document_id: UUID
    output_format: Literal["docx", "xlsx", "pptx"]
    title: str
    preview: dict[str, object]
    evidence: list[dict[str, object]]
    steps: list[ArtifactWorkflowStep] = Field(min_length=2, max_length=4)
    expires_in_seconds: int = Field(ge=1, le=300)


class ArtifactCreatedResponse(BaseModel):
    artifact_id: UUID
    document_id: UUID | None
    format: Literal["pdf", "docx", "xlsx", "pptx"]
    filename: str
    content_type: str
    sha256: str
    size_bytes: int
    validation_status: Literal["passed"]
    download_url: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: Literal["sovereignai-api"] = "sovereignai-api"


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str
    diagnostics: dict[str, str | int] | None = None
    inference_trace: list[ModelInferenceTrace] = Field(default_factory=list, max_length=128)
    execution_trace: list[PipelineExecutionTrace] = Field(default_factory=list, max_length=4)
    execution_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class RequestBodyTooLarge(Exception):
    """Raised when an HTTP body exceeds the configured bound."""
