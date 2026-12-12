from __future__ import annotations

import io
import json
import base64
import os
from pathlib import Path
from typing import Any

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from apps.api.sovereign_api.schemas import CodingTaskRequest
from core.coding import coding_worker
from core.coding.docker_runner import PreferredCodingRunner
from core.coding.pipeline import (
    MAX_CODING_CORRECTION_INPUT_CHARS,
    CodingRequest,
    analyze_python,
    encode_worker_request,
    normalize_generated_python,
)
from core.control_plane.audit import AuditEvent
from core.control_plane.authorization import (
    AuthorizationGate,
    AuthorizationRequest,
    DecisionOutcome,
    PolicyRule,
    StaticPolicyEngine,
)
from core.control_plane.identity import LocalPrincipal, LocalSessionIdentity
from core.inference.routing import CODING_MODEL_ID, ModelRegistry, ModelRouter, TaskCategory
from core.sandbox.bubblewrap import BubblewrapRunner, OperationProfile, SandboxError
from tests.helpers import TEST_TOKEN, SyncASGITestClient


class MemoryAudit:
    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    def append(self, event: AuditEvent) -> None:
        self.events.append(event)


class StubCodingRunner:
    def __init__(self, response: dict[str, Any] | None = None, error: Exception | None = None):
        self.response = response or {
            "operation": "execute",
            "status": "completed",
            "diagnostics": [],
            "stdout": "42\n",
            "stderr": "",
            "exit_code": 0,
        }
        self.error = error
        self.calls = 0
        self.last_payload: dict[str, Any] | None = None

    async def run(self, operation_id: str, payload: bytes) -> bytes:
        self.calls += 1
        assert operation_id == "coding.python"
        self.last_payload = json.loads(payload)
        assert self.last_payload["operation"] in {"analyze", "execute"}
        if self.error:
            raise self.error
        return json.dumps(self.response).encode()


def coding_client(
    tmp_path: Path,
    runner: StubCodingRunner,
    provider: object | None = None,
    permissions: frozenset[str] | None = None,
) -> SyncASGITestClient:
    settings = Settings(data_dir=tmp_path / "private-data")
    identity = LocalSessionIdentity(settings.data_dir / "auth" / "token", api_token=TEST_TOKEN)
    if permissions is not None:
        identity.principal = LocalPrincipal(principal_id="test-user", permissions=permissions)
    return SyncASGITestClient(
        create_app(
            settings,
            provider,  # type: ignore[arg-type]
            api_token=TEST_TOKEN,
            identity=identity,
            coding_runner=runner,
        )
    )


def approved_coding_execution(client: SyncASGITestClient, payload: dict[str, Any]):
    approval_response = client.post("/api/coding/execution-approval", json=payload)
    assert approval_response.status_code == 200, approval_response.text
    approval_id = approval_response.json()["approval_id"]
    approved = client.post(f"/api/approvals/{approval_id}/approve")
    assert approved.status_code == 204, approved.text
    return client.post(
        "/api/coding/tasks",
        json=payload,
        headers={"X-Approval-ID": approval_id},
    )


def test_python_analysis_is_deterministic_and_never_executes() -> None:
    assert analyze_python("print('hello')") == ["Python syntax is valid."]
    assert analyze_python("if True print('no')") == ["Syntax error at line 1: invalid syntax"]


def test_python_analysis_rejects_python_312_only_fstring_quote_reuse() -> None:
    incompatible = "totals = {'total_generation': 1.25}\nprint(f'Total: {totals['total_generation']:.2f}')"
    compatible = (
        "totals = {'total_generation': 1.25}\n"
        "value = totals['total_generation']\n"
        "print(f'Total: {value:.2f}')"
    )
    compatible_quote_styles = (
        'totals = {"total_generation": 1.25}\n'
        'print(f"Total: {totals[\'total_generation\']:.2f}")'
    )

    assert analyze_python(incompatible) == [
        "Syntax error at line 2: f-string quote reuse is not compatible with Python 3.11 and earlier"
    ]
    assert analyze_python(compatible) == ["Python syntax is valid."]
    assert analyze_python(compatible_quote_styles) == ["Python syntax is valid."]


def run_worker_request(monkeypatch: Any, code: str) -> dict[str, Any]:
    request = {"operation": "execute", "code": code, "task": "", "stdin": ""}
    captured = io.StringIO()
    monkeypatch.setattr(coding_worker.sys, "stdin", io.StringIO(json.dumps(request)))
    monkeypatch.setattr(coding_worker.sys, "stdout", captured)
    assert coding_worker.main() == 0
    return json.loads(captured.getvalue())


def test_worker_exposes_only_supplied_input_file_and_returns_bounded_outputs(monkeypatch: Any) -> None:
    name = f"sovereign-test-{os.getpid()}.csv"
    request = {
        "operation": "execute",
        "code": f"from pathlib import Path\nprint(Path('{name}').read_text())\nPath('result.json').write_text('{{\\\"ok\\\": true}}')",
        "task": "",
        "stdin": "",
        "input_files": [{"filename": name, "content_base64": base64.b64encode(b"a,b\\n1,2\\n").decode()}],
    }
    captured = io.StringIO()
    monkeypatch.setattr(coding_worker.sys, "stdin", io.StringIO(json.dumps(request)))
    monkeypatch.setattr(coding_worker.sys, "stdout", captured)
    assert coding_worker.main() == 0
    result = json.loads(captured.getvalue())
    assert result["status"] == "completed"
    assert "a,b\\n1,2\\n" in result["stdout"]
    assert result["output_files"] == [{
        "filename": "result.json",
        "content_base64": base64.b64encode(b'{"ok": true}').decode(),
    }]


def test_encoded_coding_request_with_csv_matches_worker_contract(monkeypatch: Any) -> None:
    csv_bytes = b"name,value\npart,42\n"
    request = CodingTaskRequest(
        operation="execute",
        code="from pathlib import Path\nprint(Path('rows.csv').read_text(), end='')",
        input_files=[{
            "filename": "rows.csv",
            "content_base64": base64.b64encode(csv_bytes).decode("ascii"),
        }],
    )
    encoded = encode_worker_request(request)
    payload = json.loads(encoded)
    assert set(payload) == {"operation", "code", "task", "stdin", "input_files"}
    assert payload["input_files"][0]["filename"] == "rows.csv"

    captured = io.StringIO()
    monkeypatch.setattr(coding_worker.sys, "stdin", io.StringIO(encoded.decode("utf-8")))
    monkeypatch.setattr(coding_worker.sys, "stdout", captured)
    assert coding_worker.main() == 0
    result = json.loads(captured.getvalue())
    assert result["status"] == "completed"
    assert result["stdout"] == csv_bytes.decode("utf-8")


def test_worker_imports_math_without_stdlib_name_metadata(monkeypatch: Any) -> None:
    monkeypatch.delattr(coding_worker.sys, "stdlib_module_names")

    response = run_worker_request(
        monkeypatch,
        "import math, json\nvalue = math.sqrt(9)\nif value == 3:\n    print(json.dumps(value))",
    )

    assert response["status"] == "completed"
    assert response["stdout"] == "3.0\n"
    assert response["diagnostics"] == []


def test_worker_executes_code_with_no_dependencies(monkeypatch: Any) -> None:
    response = run_worker_request(monkeypatch, "print('no imports')")

    assert response["status"] == "completed"
    assert response["stdout"] == "no imports\n"


def test_worker_rejects_unavailable_third_party_dependency(monkeypatch: Any) -> None:
    response = run_worker_request(
        monkeypatch,
        "import sovereign_missing_dependency_for_regression\nprint('unreachable')",
    )

    assert response["status"] == "failed"
    assert response["message"] == "missing_dependency:sovereign_missing_dependency_for_regression"
    assert response["diagnostics"] == ["missing_dependency"]
    assert response["stdout"] == ""
    assert "traceback" not in json.dumps(response).lower()


def test_valid_generated_python_reports_safe_dependency_preflight_failure(
    monkeypatch: Any,
) -> None:
    def failed_import(_module: str) -> None:
        raise RuntimeError("private package setup detail")

    monkeypatch.setattr(coding_worker.importlib, "import_module", failed_import)
    code = "import generated_dependency\nprint('ready')"
    assert analyze_python(code) == ["Python syntax is valid."]

    response = run_worker_request(monkeypatch, code)
    assert response["message"] == "dependency_check_failed"
    assert response["diagnostics"] == ["dependency_check_failed"]
    assert "private package setup detail" not in json.dumps(response)


def test_coding_contract_rejects_unknown_fields_and_bounds_code() -> None:
    assert CodingRequest(operation="execute", code="print(1)").code == "print(1)"
    try:
        CodingRequest(operation="execute", code="x" * 32_001)
    except ValueError:
        pass
    else:
        raise AssertionError("oversized code should be rejected")


def test_explicit_execute_returns_typed_result_and_audit(tmp_path: Path) -> None:
    runner = StubCodingRunner()
    with coding_client(tmp_path, runner) as client:
        response = approved_coding_execution(
            client, {"operation": "execute", "code": "print(42)"}
        )
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["stdout"] == "42\n"
    assert response.json()["code_sha256"]
    assert runner.calls == 1
    events = [
        json.loads(line)
        for line in (tmp_path / "private-data" / "audit" / "events.jsonl").read_text().splitlines()
    ]
    assert [event["outcome"] for event in events][-2:] == ["allowed", "completed"]


def test_execute_requires_exact_approved_one_use_capability(tmp_path: Path) -> None:
    runner = StubCodingRunner()
    payload = {"operation": "execute", "code": "print(42)"}
    with coding_client(tmp_path, runner) as client:
        missing = client.post("/api/coding/tasks", json=payload)
        assert missing.status_code == 428
        assert missing.json()["error"]["code"] == "approval_required"
        assert runner.calls == 0

        issued = client.post("/api/coding/execution-approval", json=payload)
        assert issued.status_code == 200
        approval_id = issued.json()["approval_id"]
        unapproved = client.post(
            "/api/coding/tasks", json=payload, headers={"X-Approval-ID": approval_id}
        )
        assert unapproved.status_code == 409
        assert runner.calls == 0

        assert client.post(f"/api/approvals/{approval_id}/approve").status_code == 204
        changed = client.post(
            "/api/coding/tasks",
            json={"operation": "execute", "code": "print(99)"},
            headers={"X-Approval-ID": approval_id},
        )
        assert changed.status_code == 409
        assert runner.calls == 0

        approved = client.post(
            "/api/coding/tasks", json=payload, headers={"X-Approval-ID": approval_id}
        )
        assert approved.status_code == 200
        replay = client.post(
            "/api/coding/tasks", json=payload, headers={"X-Approval-ID": approval_id}
        )
        assert replay.status_code == 409
        assert runner.calls == 1


def test_coding_execution_passes_bounded_csv_and_json_to_fixed_worker(tmp_path: Path) -> None:
    runner = StubCodingRunner()
    with coding_client(tmp_path, runner) as client:
        response = approved_coding_execution(
            client,
            {
                "operation": "execute",
                "code": "print('read inputs')",
                "input_files": [
                    {"filename": "rows.csv", "content_base64": base64.b64encode(b"a,b\\n1,2\\n").decode()},
                    {"filename": "settings.json", "content_base64": base64.b64encode(b"{} ").decode()},
                ],
            },
        )
    assert response.status_code == 200, response.text
    assert runner.last_payload is not None
    assert set(runner.last_payload) == {
        "operation", "code", "task", "stdin", "input_files"
    }
    assert [item["filename"] for item in runner.last_payload["input_files"]] == ["rows.csv", "settings.json"]
    assert base64.b64decode(runner.last_payload["input_files"][0]["content_base64"]) == b"a,b\\n1,2\\n"


def test_coding_execution_rejects_unsafe_input_filename_before_runner(tmp_path: Path) -> None:
    runner = StubCodingRunner()
    with coding_client(tmp_path, runner) as client:
        response = client.post(
            "/api/coding/tasks",
            json={
                "operation": "execute",
                "code": "print(1)",
                "input_files": [{"filename": "../secret.csv", "content_base64": "eA=="}],
            },
        )
    assert response.status_code == 422
    assert runner.calls == 0


def test_execution_failure_and_missing_dependency_are_explicit(tmp_path: Path) -> None:
    failed = StubCodingRunner(
        {
            "operation": "execute",
            "status": "failed",
            "diagnostics": [],
            "stdout": "",
            "stderr": "Traceback (most recent call last): ...",
            "exit_code": 1,
            "message": "python_execution_failed",
        }
    )
    with coding_client(tmp_path / "failed", failed) as client:
        response = approved_coding_execution(
            client, {"operation": "execute", "code": "raise RuntimeError()"}
        )
    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert response.json()["exit_code"] == 1

    missing = StubCodingRunner(
        {
            "operation": "execute",
            "status": "failed",
            "diagnostics": [],
            "stdout": "",
            "stderr": "",
            "exit_code": 1,
            "message": "missing_dependency:uninstalled_package_xyz",
        }
    )
    with coding_client(tmp_path / "missing", missing) as client:
        response = approved_coding_execution(
            client,
            {"operation": "execute", "code": "import uninstalled_package_xyz"},
        )
    assert response.status_code == 200
    assert response.json()["message"] == "missing_dependency:uninstalled_package_xyz"


def test_runner_errors_fail_closed_at_api_boundary(tmp_path: Path) -> None:
    runner = StubCodingRunner(error=SandboxError("operation_timeout"))
    with coding_client(tmp_path, runner) as client:
        response = approved_coding_execution(
            client, {"operation": "execute", "code": "while True: pass"}
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "operation_timeout"


def test_model_operations_fail_explicitly_when_local_runtime_is_unavailable(tmp_path: Path) -> None:
    runner = StubCodingRunner()
    with coding_client(tmp_path, runner) as client:
        response = client.post(
            "/api/coding/tasks", json={"operation": "generate", "task": "write a function"}
        )
    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert "Ollama" in response.json()["message"]
    assert runner.calls == 0


def test_coding_execution_policy_denial_prevents_runner() -> None:
    audit = MemoryAudit()
    gate = AuthorizationGate(
        StaticPolicyEngine((PolicyRule("coding.execute", "coding:execute"),), "test-v1"),
        audit,
    )
    request = AuthorizationRequest.from_validated_arguments(
        request_id="coding-deny",
        principal_id="test-user",
        permissions=frozenset(),
        action="coding.execute",
        resource_id="sha256:" + "0" * 64,
        arguments={"code": "print(1)"},
    )
    result = gate.authorize(request)
    assert result.outcome is DecisionOutcome.DENIED
    assert audit.events[0].outcome == "denied"


def test_api_policy_denial_is_audited_and_does_not_start_runner(tmp_path: Path) -> None:
    runner = StubCodingRunner()
    with coding_client(tmp_path, runner, permissions=frozenset({"coding:analyze"})) as client:
        response = client.post(
            "/api/coding/tasks", json={"operation": "execute", "code": "print(1)"}
        )
    assert response.status_code == 403
    assert runner.calls == 0
    events = [
        json.loads(line)
        for line in (tmp_path / "private-data" / "audit" / "events.jsonl").read_text().splitlines()
    ]
    assert events[-1]["action"] == "coding.execute"
    assert events[-1]["outcome"] == "denied"


def test_coding_profile_has_networkless_fixed_bounded_command(tmp_path: Path) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text("pass", encoding="utf-8")
    profile = OperationProfile(
        operation_id="coding.python",
        worker_script=worker,
        timeout_seconds=10,
        cpu_seconds=5,
        memory_bytes=256 * 1024 * 1024,
        process_limit=8,
        tmpfs_bytes=8 * 1024 * 1024,
        max_output_bytes=64 * 1024,
    )
    runner = BubblewrapRunner((profile,))
    command = runner._command(profile)
    assert "--unshare-net" in command
    assert "--ro-bind" in command
    assert "/home" not in command
    assert "--tmpfs" in command
    assert "--cpu=5:6" in command
    assert f"--as={256 * 1024 * 1024}:{256 * 1024 * 1024}" in command
    assert "--nproc=8:8" in command
    assert f"--fsize={64 * 1024}:{64 * 1024}" in command


def test_qwen_coder_is_registered_only_for_coding_with_6gb_admission() -> None:
    model = next(item for item in ModelRegistry().entries() if item.model_id == CODING_MODEL_ID)
    assert model.capabilities == frozenset({TaskCategory.CODING.value})
    assert model.estimated_vram_mib == 2400
    assert model.local and model.enabled


class LocalCodingProvider:
    model = "qwen2.5:3b"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def list_installed_models(self) -> set[str]:
        return {CODING_MODEL_ID}

    async def list_resident_models(self) -> dict[str, int]:
        return {}

    async def generate_for_model(self, model: str, prompt: str, schema: dict[str, object]) -> str:
        self.calls.append(model)
        return json.dumps({"content": "print(42)\n", "explanation": "Prints 42."})


class SequenceCodingProvider(LocalCodingProvider):
    def __init__(self, outputs: list[str]) -> None:
        super().__init__()
        self.outputs = outputs
        self.prompts: list[str] = []

    async def generate_for_model(self, model: str, prompt: str, schema: dict[str, object]) -> str:
        self.calls.append(model)
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def test_model_generation_uses_selected_local_coding_model(tmp_path: Path) -> None:
    provider = LocalCodingProvider()
    router = ModelRouter(
        provider,
        default_model_ids={"coding": CODING_MODEL_ID},
    )
    runner = StubCodingRunner()
    with coding_client(tmp_path, runner, router) as client:
        response = client.post(
            "/api/coding/tasks",
            json={"operation": "generate", "task": "print the answer to life"},
        )
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["generated_code"] == "print(42)\n"
    assert response.json()["model_id"] == CODING_MODEL_ID
    trace = response.json()["model_trace"]
    assert len(trace) == 1
    assert trace[0]["model_id"] == CODING_MODEL_ID
    assert trace[0]["selected_by_router"] is True
    assert trace[0]["used_for_inference"] is True
    assert trace[0]["status"] == "completed"
    audit_events = [
        json.loads(line)
        for line in (tmp_path / "private-data" / "audit" / "events.jsonl")
        .read_text()
        .splitlines()
    ]
    inference_event = next(event for event in audit_events if event["action"] == "inference.coding")
    assert inference_event["model_id"] == CODING_MODEL_ID
    assert inference_event["inference_started_at"]
    assert inference_event["inference_completed_at"]
    assert inference_event["inference_duration_ms"] >= 0
    assert inference_event["model_used"] is True
    assert provider.calls == [CODING_MODEL_ID]
    assert runner.calls == 0


def test_generation_normalizes_fence_and_corrects_malformed_plain_text_once(
    tmp_path: Path,
) -> None:
    original = (
        "```python\n"
        "def check_value(value):\n"
        "    return value > 0\n"
        "This line should not be here\n"
        "```"
    )
    corrected_source = "def check_value(value):\n    return value > 0"
    corrected = f"```python\n{corrected_source}\n```"
    provider = SequenceCodingProvider(
        [
            json.dumps({"content": original, "explanation": "Checks a value."}),
            json.dumps({"content": corrected}),
        ]
    )
    router = ModelRouter(provider, default_model_ids={"coding": CODING_MODEL_ID})
    runner = StubCodingRunner()

    with coding_client(tmp_path, runner, router) as client:
        response = client.post(
            "/api/coding/tasks",
            json={"operation": "generate", "task": "Write a positive-value check."},
        )

    result = response.json()
    assert response.status_code == 200
    assert result["status"] == "completed"
    assert result["validation_status"] == "valid"
    assert result["original_generated_output"] == original
    assert result["generated_code"] == corrected_source
    assert result["diagnostics"] == [
        "Python syntax is valid.",
        "Syntax validation passed after one correction attempt.",
    ]
    assert result["correction_attempted"] is True
    assert "one complete, self-contained Python script" in provider.prompts[0]
    assert "no Markdown fences" in provider.prompts[0]
    assert "Syntax diagnostic:" in provider.prompts[1]
    assert "full corrected, self-contained Python script" in provider.prompts[1]
    assert len(provider.calls) == 2
    assert runner.calls == 0


def test_generation_repairs_incompatible_fstring_without_changing_logic(tmp_path: Path) -> None:
    incompatible = (
        "totals = {'total_generation': 1.25}\n"
        "print(f'Total: {totals['total_generation']:.2f}')"
    )
    corrected = (
        "totals = {'total_generation': 1.25}\n"
        "value = totals['total_generation']\n"
        "print(f'Total: {value:.2f}')"
    )
    provider = SequenceCodingProvider([
        json.dumps({"content": incompatible}),
        json.dumps({"content": corrected}),
    ])
    router = ModelRouter(provider, default_model_ids={"coding": CODING_MODEL_ID})
    runner = StubCodingRunner()

    with coding_client(tmp_path, runner, router) as client:
        response = client.post(
            "/api/coding/tasks",
            json={"operation": "generate", "task": "Print the total generation."},
        )

    result = response.json()
    assert response.status_code == 200
    assert result["status"] == "completed"
    assert result["generated_code"] == corrected
    assert result["correction_attempted"] is True
    assert "Python 3.10-compatible syntax" in provider.prompts[0]
    assert "different quote delimiters" in provider.prompts[0]
    assert "smallest syntax-only change" in provider.prompts[1]
    assert "preserves intended logic and behavior" in provider.prompts[1]
    assert "Python 3.10-compatible syntax" in provider.prompts[1]
    assert runner.calls == 0


def test_failed_correction_preserves_original_and_does_not_retry(tmp_path: Path) -> None:
    original = "```python\nif ready print('go')\n```\nThis is malformed output."
    provider = SequenceCodingProvider(
        [
            json.dumps({"content": original}),
            json.dumps({"content": "if ready print('still invalid')"}),
        ]
    )
    router = ModelRouter(provider, default_model_ids={"coding": CODING_MODEL_ID})
    runner = StubCodingRunner()

    with coding_client(tmp_path, runner, router) as client:
        response = client.post(
            "/api/coding/tasks",
            json={"operation": "generate", "task": "Write a conditional."},
        )

    result = response.json()
    assert response.status_code == 200
    assert result["status"] == "failed"
    assert result["validation_status"] == "invalid"
    assert result["original_generated_output"] == original
    assert result["generated_code"] == original.strip()
    assert result["correction_attempted"] is True
    assert "One correction attempt did not produce valid Python" in result["diagnostics"][-1]
    assert len(provider.calls) == 2
    assert runner.calls == 0


def test_oversized_invalid_generation_skips_correction(tmp_path: Path) -> None:
    original = "if ready print('go')\n" + ("#" + "x" * 100 + "\n") * 160
    assert len(original) > MAX_CODING_CORRECTION_INPUT_CHARS
    provider = SequenceCodingProvider([json.dumps({"content": original})])
    router = ModelRouter(provider, default_model_ids={"coding": CODING_MODEL_ID})
    runner = StubCodingRunner()

    with coding_client(tmp_path, runner, router) as client:
        response = client.post(
            "/api/coding/tasks",
            json={"operation": "generate", "task": "Write a conditional."},
        )

    result = response.json()
    assert response.status_code == 200
    assert result["validation_status"] == "invalid"
    assert result["original_generated_output"] == original
    assert any("skipped because output exceeded" in item for item in result["diagnostics"])
    assert len(provider.calls) == 1
    assert runner.calls == 0


def test_generated_python_normalization_only_removes_complete_outer_fence() -> None:
    assert normalize_generated_python("```py\nprint(1)\n```") == "print(1)"
    prose = "Here is the code:\n```python\nprint(1)\n```"
    assert normalize_generated_python(prose) == prose


def test_docker_profile_is_rootless_preferred_fixed_and_restricted(tmp_path: Path) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text("pass", encoding="utf-8")
    fallback = BubblewrapRunner(())
    runner = PreferredCodingRunner(fallback, worker=worker.resolve())
    command = runner._docker_command("sovereign-coding-test")
    for option in (
        "--pull=never",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--pids-limit",
        "8",
        "--memory",
        "256m",
        "--cpus",
        "0.5",
        "--tmpfs",
        "--mount",
    ):
        assert option in command
    assert "--privileged" not in command
    assert "/var/run/docker.sock" not in command
    assert command.count("--mount") == 1
    assert any(str(worker) in argument for argument in command)
