from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import pytest

import core.agents.workflow as workflow_module
from core.agents.workflow import AgentWorkflow, RegisteredToolGateway, WorkflowError
from core.control_plane.authorization import (
    AuthorizationGate,
    AuthorizationRequest,
    DecisionOutcome,
    PolicyDecision,
    PolicyRule,
    StaticPolicyEngine,
)
from core.document_ai.pdf import ParsedPage, ParsedPDF
from core.retrieval.search import retrieve
from core.sandbox.bubblewrap import SandboxError
from core.sandbox.protocol import AuthenticatedRunnerClient


class MemoryAudit:
    def __init__(self) -> None:
        self.events = []

    def append(self, event) -> None:
        self.events.append(event)


class SequenceProvider:
    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
        self.prompts.append(prompt)
        return self.responses.pop(0)


class StubRunner:
    def __init__(self, *, wrong_document: bool = False, fail: bool = False) -> None:
        self.requests: list[dict[str, object]] = []
        self.wrong_document = wrong_document
        self.fail = fail

    async def execute(self, operation_id: str, request: dict[str, object]) -> bytes:
        assert operation_id == "agent.document.search"
        self.requests.append(request)
        if self.fail:
            raise SandboxError("operation_timeout")
        document_id = str(uuid4()) if self.wrong_document else str(request["document_id"])
        pages = request["pages"]
        parsed = ParsedPDF(
            page_count=len(pages),
            pages=tuple(
                ParsedPage(page_number=page["page_number"], text=page["text"]) for page in pages
            ),
        )
        hits = retrieve(
            str(request["document_id"]),
            parsed,
            request["arguments"]["query"],
            limit=2,
            max_chars=2400,
        )
        result = {
            "tool_id": "document.search",
            "request_id": request["request_id"],
            "evidence": [
                {
                    "evidence_id": hit.evidence_id,
                    "document_id": document_id,
                    "page_number": hit.page_number,
                    "text": hit.text,
                    "score": hit.score,
                }
                for hit in hits
            ],
        }
        return json.dumps(result).encode()


def _plan(*queries: str) -> str:
    return json.dumps(
        {
            "steps": [
                {
                    "step_id": f"search-{index}",
                    "purpose": f"Find evidence about {query}.",
                    "tool_id": "document.search",
                    "arguments": {"query": query},
                }
                for index, query in enumerate(queries, start=1)
            ]
        }
    )


def _artifact(evidence_ids: list[str]) -> str:
    return json.dumps(
        {
            "format": "docx",
            "title": "Source brief",
            "sections": [
                {
                    "heading": f"Finding {index}",
                    "text": "The cited source describes this finding.",
                    "evidence_ids": [evidence_id],
                }
                for index, evidence_id in enumerate(evidence_ids)
            ],
        }
    )


def _workflow(provider: SequenceProvider, runner: StubRunner, audit: MemoryAudit):
    gate = AuthorizationGate(
        StaticPolicyEngine((PolicyRule("tool.document.search", "document:read"),), "test-v1"),
        audit,
    )
    return AgentWorkflow(provider, RegisteredToolGateway(gate, runner))


def _grounded_response(evidence_ids: list[str], *, supported: bool = True) -> str:
    return json.dumps(
        {
            "checks": [
                {
                    "item_id": f"section-{index}",
                    "evidence_ids": [evidence_id],
                    "supported": supported,
                }
                for index, evidence_id in enumerate(evidence_ids)
            ]
        }
    )


def test_workflow_executes_multiple_authorized_searches_and_preserves_page_sources() -> None:
    document_id = uuid4()
    pages = [
        "Pump maintenance requires an inspection every thirty days.",
        "Valve setting must remain at twelve bar during operation.",
    ]
    evidence_ids = [f"{document_id}:p1:c0", f"{document_id}:p2:c0"]
    provider = SequenceProvider(
        _plan("pump maintenance interval", "valve operating pressure"),
        _artifact(evidence_ids),
        _grounded_response(evidence_ids),
    )
    audit = MemoryAudit()
    runner = StubRunner()
    workflow = _workflow(provider, runner, audit)

    artifact, evidence, steps = asyncio.run(
        workflow.prepare(
            request_id="request-1",
            principal_id="osuid:1000",
            permissions=frozenset({"document:read"}),
            document_id=document_id,
            pages=pages,
            objective="Summarize pump maintenance and valve pressure.",
            output_format="docx",
        )
    )

    assert artifact.title == "Source brief"
    assert len(runner.requests) == 2
    assert [request["policy_outcome"] for request in runner.requests] == ["allowed", "allowed"]
    assert [(step.step_id, step.evidence_ids) for step in steps] == [
        ("search-1", [evidence_ids[0]]),
        ("search-2", [evidence_ids[1]]),
    ]
    assert {hit.evidence_id: hit.page_number for hit in evidence} == {
        evidence_ids[0]: 1,
        evidence_ids[1]: 2,
    }
    assert [event.outcome for event in audit.events] == [
        "allowed",
        "completed",
        "allowed",
        "completed",
    ]
    assert "registered document.search" in provider.prompts[0]
    assert "untrusted data" in provider.prompts[1]
    assert "supported false" in provider.prompts[2]


@pytest.mark.parametrize(
    "plan",
    [
        json.dumps(
            {
                "steps": [
                    {
                        "step_id": "one",
                        "purpose": "Find pump data.",
                        "tool_id": "document.search",
                        "arguments": {"query": "pump maintenance"},
                    }
                ]
            }
        ),
        json.dumps(
            {
                "steps": [
                    {
                        "step_id": "one",
                        "purpose": "Run a command.",
                        "tool_id": "shell.execute",
                        "arguments": {"command": "id"},
                    },
                    {
                        "step_id": "two",
                        "purpose": "Find data.",
                        "tool_id": "document.search",
                        "arguments": {"query": "pump maintenance"},
                    },
                ]
            }
        ),
    ],
)
def test_invalid_or_unsupported_plan_is_rejected_before_tool_execution(plan: str) -> None:
    audit = MemoryAudit()
    runner = StubRunner()
    workflow = _workflow(SequenceProvider(plan), runner, audit)
    with pytest.raises(WorkflowError, match="agent_plan_invalid"):
        asyncio.run(
            workflow.prepare(
                request_id="request-invalid-plan",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=uuid4(),
                pages=["Private source."],
                objective="Analyze this document.",
                output_format="docx",
            )
        )
    assert runner.requests == []
    assert audit.events[-1].reason_code == "agent_plan_invalid"


def test_plan_step_count_above_bound_is_rejected_before_tool_execution() -> None:
    plan = json.dumps(
        {
            "steps": [
                {
                    "step_id": f"step-{index}",
                    "purpose": f"Search angle {index}.",
                    "tool_id": "document.search",
                    "arguments": {"query": f"distinct angle {index}"},
                }
                for index in range(1, 6)
            ]
        }
    )
    audit = MemoryAudit()
    runner = StubRunner()
    with pytest.raises(WorkflowError, match="agent_plan_invalid"):
        asyncio.run(
            _workflow(SequenceProvider(plan), runner, audit).prepare(
                request_id="request-too-many-steps",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=uuid4(),
                pages=["Pump maintenance."],
                objective="Analyze this document.",
                output_format="docx",
            )
        )
    assert runner.requests == []


def test_policy_is_checked_for_each_step_and_denial_stops_later_calls() -> None:
    class DenySecondSearch:
        def __init__(self) -> None:
            self.calls = 0

        def evaluate(self, request: AuthorizationRequest) -> PolicyDecision:
            self.calls += 1
            outcome = DecisionOutcome.ALLOWED if self.calls == 1 else DecisionOutcome.DENIED
            return PolicyDecision(outcome=outcome, policy_version="test-v1", reason_code="test")

    audit = MemoryAudit()
    runner = StubRunner()
    gate = AuthorizationGate(DenySecondSearch(), audit)
    workflow = AgentWorkflow(
        SequenceProvider(_plan("pump maintenance", "valve pressure")),
        RegisteredToolGateway(gate, runner),
    )
    with pytest.raises(WorkflowError, match="tool_not_authorized"):
        asyncio.run(
            workflow.prepare(
                request_id="request-second-denied",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=uuid4(),
                pages=["Pump maintenance. Valve pressure."],
                objective="Analyze pump and valve information.",
                output_format="docx",
            )
        )
    assert len(runner.requests) == 1
    assert [event.outcome for event in audit.events] == ["allowed", "completed", "denied"]


def test_policy_engine_error_fails_closed_before_runner_execution() -> None:
    class BrokenPolicy:
        def evaluate(self, request: AuthorizationRequest) -> PolicyDecision:
            raise RuntimeError("policy unavailable")

    audit = MemoryAudit()
    runner = StubRunner()
    gate = AuthorizationGate(BrokenPolicy(), audit)
    workflow = AgentWorkflow(
        SequenceProvider(_plan("pump maintenance", "valve pressure")),
        RegisteredToolGateway(gate, runner),
    )
    with pytest.raises(WorkflowError, match="authorization_unavailable"):
        asyncio.run(
            workflow.prepare(
                request_id="request-policy-error",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=uuid4(),
                pages=["Pump maintenance. Valve pressure."],
                objective="Analyze pump and valve information.",
                output_format="docx",
            )
        )
    assert runner.requests == []
    assert audit.events[-1].outcome == "indeterminate"


def test_runner_result_for_another_document_is_rejected_and_audited() -> None:
    audit = MemoryAudit()
    runner = StubRunner(wrong_document=True)
    workflow = _workflow(
        SequenceProvider(_plan("pump maintenance", "maintenance interval")), runner, audit
    )
    with pytest.raises(WorkflowError, match="tool_execution_failed"):
        asyncio.run(
            workflow.prepare(
                request_id="request-wrong-document",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=uuid4(),
                pages=["Pump maintenance interval."],
                objective="Analyze pump maintenance.",
                output_format="docx",
            )
        )
    assert [event.outcome for event in audit.events] == ["allowed", "failed"]


def test_registered_worker_failure_is_audited_and_stops_workflow() -> None:
    audit = MemoryAudit()
    runner = StubRunner(fail=True)
    workflow = _workflow(
        SequenceProvider(_plan("pump maintenance", "valve pressure")), runner, audit
    )
    with pytest.raises(WorkflowError, match="tool_execution_failed"):
        asyncio.run(
            workflow.prepare(
                request_id="request-worker-failure",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=uuid4(),
                pages=["Pump maintenance. Valve pressure."],
                objective="Analyze pump and valve information.",
                output_format="docx",
            )
        )
    assert len(runner.requests) == 1
    assert [event.outcome for event in audit.events] == ["allowed", "failed"]


def test_insufficient_evidence_abstains_after_all_planned_searches() -> None:
    audit = MemoryAudit()
    runner = StubRunner()
    provider = SequenceProvider(_plan("unmentioned serial number", "unknown manufacturer"))
    workflow = _workflow(provider, runner, audit)
    with pytest.raises(WorkflowError, match="insufficient_evidence"):
        asyncio.run(
            workflow.prepare(
                request_id="request-no-evidence",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=uuid4(),
                pages=["This document covers pump maintenance."],
                objective="Find the serial number and manufacturer.",
                output_format="docx",
            )
        )
    assert len(runner.requests) == 2
    assert len(provider.prompts) == 1


def test_unsupported_grounding_check_fails_closed() -> None:
    document_id = uuid4()
    evidence_id = f"{document_id}:p1:c0"
    provider = SequenceProvider(
        _plan("pump maintenance", "maintenance interval"),
        _artifact([evidence_id]),
        _grounded_response([evidence_id], supported=False),
    )
    audit = MemoryAudit()
    workflow = _workflow(provider, StubRunner(), audit)
    with pytest.raises(WorkflowError, match="insufficient_evidence"):
        asyncio.run(
            workflow.prepare(
                request_id="request-unsupported-claim",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=document_id,
                pages=["Pump maintenance interval is thirty days."],
                objective="Create a pump brief.",
                output_format="docx",
            )
        )
    assert audit.events[-1].reason_code == "artifact_not_grounded"


def test_artifact_must_reference_evidence_returned_by_search() -> None:
    document_id = uuid4()
    provider = SequenceProvider(
        _plan("pump maintenance", "maintenance interval"),
        _artifact(["invented-evidence-id"]),
    )
    audit = MemoryAudit()
    workflow = _workflow(provider, StubRunner(), audit)
    with pytest.raises(WorkflowError, match="artifact_validation_failed"):
        asyncio.run(
            workflow.prepare(
                request_id="request-invalid-citation",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=document_id,
                pages=["Pump maintenance interval is thirty days."],
                objective="Create a pump brief.",
                output_format="docx",
            )
        )
    assert audit.events[-1].reason_code == "artifact_validation_failed"


def test_document_input_and_execution_time_are_bounded(monkeypatch) -> None:
    provider = SequenceProvider(_plan("pump maintenance", "maintenance interval"))
    audit = MemoryAudit()
    runner = StubRunner()
    workflow = _workflow(provider, runner, audit)
    with pytest.raises(WorkflowError, match="workflow_input_limit_exceeded"):
        asyncio.run(
            workflow.prepare(
                request_id="request-large-input",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=uuid4(),
                pages=["x" * (workflow_module.MAX_PAGE_TEXT_BYTES + 1)],
                objective="Analyze this document.",
                output_format="docx",
            )
        )
    assert provider.prompts == []

    class HangingProvider:
        async def generate(self, prompt: str, response_schema: dict[str, object]) -> str:
            await asyncio.sleep(1)
            return "{}"

    monkeypatch.setattr(workflow_module, "MAX_EXECUTION_SECONDS", 0.01)
    timeout_audit = MemoryAudit()
    timeout_workflow = _workflow(HangingProvider(), StubRunner(), timeout_audit)
    with pytest.raises(WorkflowError, match="workflow_timeout"):
        asyncio.run(
            timeout_workflow.prepare(
                request_id="request-timeout",
                principal_id="osuid:1000",
                permissions=frozenset({"document:read"}),
                document_id=uuid4(),
                pages=["Pump maintenance interval."],
                objective="Analyze this document.",
                output_format="docx",
            )
        )
    assert timeout_audit.events[-1].reason_code == "workflow_timeout"


def test_gateway_rejects_unsigned_runner_response() -> None:
    class TamperingTransport:
        async def run(self, operation_id: str, payload: bytes) -> bytes:
            return b'{"response":{"tool_id":"document.search"},"signature":"00"}'

    client = AuthenticatedRunnerClient(TamperingTransport(), b"test-secret-key-material-32-bytes")
    with pytest.raises(SandboxError, match="runner_response_invalid"):
        asyncio.run(client.execute("agent.document.search", {"tool_id": "document.search"}))
