"""Deterministic coding analysis and typed requests for isolated execution."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import tokenize
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from core.inference.routing import ModelInferenceTrace

_PYTHON_FENCE = re.compile(
    r"\A```(?:python|py)?[ \t]*\r?\n(?P<source>.*?)\r?\n```[ \t]*\Z",
    re.IGNORECASE | re.DOTALL,
)
_FSTRING_OPEN = re.compile(r'''(?is)^([rubf]*)("{3}|'{3}|"|')''')
MAX_CODING_CORRECTION_INPUT_CHARS = 16_000


class CodingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    operation: Literal["analyze", "execute", "generate", "explain", "review"]
    code: str = Field(default="", max_length=32_000)
    task: str = Field(default="", max_length=2_000)
    context: str = Field(default="", max_length=16_000)
    stdin: str = Field(default="", max_length=4_096)
    capture_details: bool = False


class CodingInputFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    filename: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9][A-Za-z0-9._ -]*$")
    content_base64: str = Field(min_length=4, max_length=11_200_000)


class CodingResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal["analyze", "execute", "generate", "explain", "review"]
    status: Literal["completed", "failed", "unavailable"]
    code_sha256: str | None = None
    diagnostics: list[str] = Field(default_factory=list, max_length=100)
    stdout: str = Field(default="", max_length=65_536)
    stderr: str = Field(default="", max_length=16_384)
    exit_code: int | None = None
    message: str | None = Field(default=None, max_length=500)
    generated_code: str | None = Field(default=None, max_length=32_000)
    original_generated_output: str | None = Field(default=None, max_length=32_000)
    validation_status: Literal["valid", "invalid"] | None = None
    correction_attempted: bool = False
    explanation: str | None = Field(default=None, max_length=8_000)
    model_id: str | None = Field(default=None, max_length=128)
    model_trace: list[ModelInferenceTrace] = Field(default_factory=list, max_length=128)
    output_files: list[CodingInputFile] = Field(default_factory=list, max_length=8)
    execution_id: str | None = None


class CodingPipelineError(Exception):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(code)


def analyze_python(code: str) -> list[str]:
    """Parse untrusted Python without executing it and report syntax diagnostics."""
    if not code.strip():
        raise CodingPipelineError("code_required", "Enter Python code to analyze.")
    try:
        ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return [f"Syntax error at line {exc.lineno or 0}: {exc.msg}"]
    incompatible_fstring_line = _pre_312_fstring_quote_reuse_line(code)
    if incompatible_fstring_line is not None:
        return [
            "Syntax error at line "
            f"{incompatible_fstring_line}: f-string quote reuse is not compatible "
            "with Python 3.11 and earlier"
        ]
    return ["Python syntax is valid."]


def _pre_312_fstring_quote_reuse_line(code: str) -> int | None:
    """Find f-string expressions that rely on Python 3.12's quote-reuse grammar."""
    if not hasattr(tokenize, "FSTRING_START"):
        # Older supported interpreters reject this syntax in ast.parse already.
        return None
    active_fstrings: list[str] = []
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.FSTRING_START:
            opening = _FSTRING_OPEN.match(token.string)
            if opening is None:
                continue
            delimiter = opening.group(2)
            if delimiter in active_fstrings:
                return token.start[0]
            active_fstrings.append(delimiter)
        elif token.type == tokenize.FSTRING_END and active_fstrings:
            active_fstrings.pop()
        elif token.type == tokenize.STRING and active_fstrings:
            opening = _FSTRING_OPEN.match(token.string)
            if opening is not None and opening.group(2) in active_fstrings:
                return token.start[0]
    return None


def normalize_generated_python(output: str) -> str:
    """Remove only one complete outer Python fence; leave prose for validation to reject."""
    candidate = output.strip()
    fenced = _PYTHON_FENCE.fullmatch(candidate)
    return fenced.group("source") if fenced is not None else output


def encode_worker_request(request: CodingRequest) -> bytes:
    payload = request.model_dump(
        include={"operation", "code", "task", "stdin", "input_files"}
    )
    payload.setdefault("input_files", [])
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


def code_digest(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()
