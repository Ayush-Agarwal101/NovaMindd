"""Typed, bounded contracts for one cross-pipeline industrial workflow."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ReasoningFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, max_length=800)
    source_refs: list[str] = Field(min_length=1, max_length=8)


class IndustrialReasoningDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: str = Field(min_length=1, max_length=1600)
    findings: list[ReasoningFinding] = Field(min_length=1, max_length=8)
    recommendation: str = Field(min_length=1, max_length=1200)
    uncertainties: list[str] = Field(max_length=8)


class IndustrialWorkflowStage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: Literal["document", "vision", "reasoning", "coding"]
    status: Literal["completed"]
    request_id: str = Field(min_length=1, max_length=128)
    output_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def output_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
