"""Fixed Bubblewrap worker; user code runs only inside the parent sandbox profile."""

from __future__ import annotations

import ast
import base64
import contextlib
import importlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import traceback
from typing import Any


class BoundedText(io.TextIOBase):
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.parts: list[str] = []
        self.size = 0

    def write(self, text: str) -> int:
        remaining = self.limit - self.size
        if remaining <= 0:
            raise OutputLimitExceeded
        chunk = text[:remaining]
        self.parts.append(chunk)
        self.size += len(chunk)
        if len(chunk) != len(text):
            raise OutputLimitExceeded
        return len(text)

    def getvalue(self) -> str:
        return "".join(self.parts)


class OutputLimitExceeded(Exception):
    pass


class WorkerRequestError(ValueError):
    """A bounded, safe worker request validation failure."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def main() -> int:
    payload: object = None
    phase = "request_validation"
    workdir: str | None = None
    original_cwd = os.getcwd()
    try:
        payload = json.loads(sys.stdin.read(25 * 1024 * 1024 + 1))
        if not isinstance(payload, dict) or set(payload) not in (
            {"operation", "code", "task", "stdin"},
            {"operation", "code", "task", "stdin", "input_files"},
        ):
            raise WorkerRequestError("worker_request_fields_invalid")
        payload.setdefault("input_files", [])
        operation, code = payload["operation"], payload["code"]
        if operation not in {"analyze", "execute"}:
            raise WorkerRequestError("worker_operation_invalid")
        if not isinstance(code, str):
            raise WorkerRequestError("worker_code_invalid")
        if not isinstance(payload["task"], str) or not isinstance(payload["stdin"], str):
            raise WorkerRequestError("worker_text_fields_invalid")
        files = payload["input_files"]
        if not isinstance(files, list) or len(files) > 8:
            raise WorkerRequestError("worker_input_files_invalid")
        total_file_bytes = 0
        input_names: set[str] = set()
        workdir = tempfile.mkdtemp(prefix="sovereign-coding-", dir="/tmp")
        for item in files:
            if not isinstance(item, dict) or set(item) != {"filename", "content_base64"}:
                raise WorkerRequestError("worker_input_file_invalid")
            name, encoded = item["filename"], item["content_base64"]
            if not isinstance(name, str) or not isinstance(encoded, str) or not name or len(name) > 120:
                raise WorkerRequestError("worker_input_file_invalid")
            if name in input_names or name in {"worker.py", "." , ".."} or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._ -" for c in name):
                raise WorkerRequestError("worker_input_filename_invalid")
            try:
                content = base64.b64decode(encoded, validate=True)
            except (ValueError, base64.binascii.Error) as exc:
                raise WorkerRequestError("worker_input_file_invalid") from exc
            total_file_bytes += len(content)
            if total_file_bytes > 8 * 1024 * 1024:
                raise WorkerRequestError("worker_input_files_limit_exceeded")
            input_names.add(name)
            with open(os.path.join(workdir, name), "xb") as stream:
                stream.write(content)
        if len(code) > 32_000:
            raise WorkerRequestError("worker_code_limit_exceeded")
        phase = "syntax_validation"
        tree = ast.parse(code, mode="exec")
        if operation == "analyze":
            result = {
                "operation": operation,
                "status": "completed",
                "diagnostics": ["Python syntax is valid."],
                "stdout": "",
                "stderr": "",
                "exit_code": 0,
            }
        else:
            # Resolve every import in this worker's own interpreter. This avoids
            # relying on version-specific stdlib metadata or paths from another runtime.
            phase = "dependency_preflight"
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = (alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules = (node.module.split(".")[0],)
                else:
                    continue
                for module in modules:
                    importlib.import_module(module)
            phase = "python_execution"
            stdout, stderr = BoundedText(32_768), BoundedText(8_192)
            scope: dict[str, Any] = {"__name__": "__main__", "__builtins__": __builtins__}
            sys.stdin = io.StringIO(payload["stdin"][:4096])
            try:
                os.chdir(workdir)
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    exec(compile(tree, "<sovereign-user-code>", "exec"), scope, scope)
                status, exit_code, message = "completed", 0, None
            except OutputLimitExceeded:
                status, exit_code, message = "failed", 1, "output_limit_exceeded"
            except BaseException:
                stderr.write(traceback.format_exc(limit=8)[-8_000:])
                status, exit_code, message = "failed", 1, "python_execution_failed"
            output_files = []
            if status == "completed":
                output_total = 0
                for name in sorted(os.listdir(workdir)):
                    if name in input_names or name in {"worker.py", ".", ".."}:
                        continue
                    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,119}", name):
                        continue
                    path = os.path.join(workdir, name)
                    if not os.path.isfile(path) or os.path.islink(path):
                        continue
                    with open(path, "rb") as stream:
                        content = stream.read(128 * 1024 + 1)
                    output_total += len(content)
                    if len(content) > 128 * 1024 or output_total > 512 * 1024 or len(output_files) >= 8:
                        status, exit_code, message = "failed", 1, "output_file_limit_exceeded"
                        output_files = []
                        break
                    output_files.append({"filename": name, "content_base64": base64.b64encode(content).decode("ascii")})
            result = {
                "operation": operation,
                "status": status,
                "diagnostics": [],
                "stdout": stdout.getvalue(),
                "stderr": stderr.getvalue(),
                "exit_code": exit_code,
                "message": message,
                "output_files": output_files,
            }
    except WorkerRequestError as exc:
        result = {
            "operation": "execute",
            "status": "failed",
            "diagnostics": [exc.code],
            "stdout": "",
            "stderr": "",
            "exit_code": 1,
            "message": exc.code,
        }
    except json.JSONDecodeError:
        result = {
            "operation": "execute",
            "status": "failed",
            "diagnostics": ["worker_request_json_invalid"],
            "stdout": "",
            "stderr": "",
            "exit_code": 1,
            "message": "worker_request_json_invalid",
        }
    except ModuleNotFoundError as exc:
        result = {
            "operation": "execute",
            "status": "failed",
            "diagnostics": ["missing_dependency"],
            "stdout": "",
            "stderr": "",
            "exit_code": 1,
            "message": f"missing_dependency:{exc.name}",
        }
    except SyntaxError as exc:
        result = {
            "operation": payload.get("operation", "execute")
            if isinstance(payload, dict)
            else "execute",
            "status": "failed",
            "diagnostics": [f"Syntax error at line {exc.lineno or 0}: {exc.msg}"],
            "stdout": "",
            "stderr": "",
            "exit_code": 1,
            "message": "python_syntax_invalid",
        }
    except Exception:
        failure_code = {
            "request_validation": "worker_request_invalid",
            "syntax_validation": "python_syntax_check_failed",
            "dependency_preflight": "dependency_check_failed",
            "python_execution": "coding_worker_failed",
        }.get(phase, "coding_worker_failed")
        result = {
            "operation": "execute",
            "status": "failed",
            "diagnostics": [failure_code],
            "stdout": "",
            "stderr": "",
            "exit_code": 1,
            "message": failure_code,
        }
    try:
        os.chdir(original_cwd)
    except OSError:
        pass
    if workdir is not None:
        shutil.rmtree(workdir, ignore_errors=True)
    sys.stdout.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
