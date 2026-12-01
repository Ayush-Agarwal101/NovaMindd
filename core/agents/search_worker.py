"""Fixed search operation for the authenticated, networkless sandbox runner."""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

MAX_INPUT = 25 * 1024 * 1024
MAX_OUTPUT = 8 * 1024 * 1024
MAX_PAGES = 500
MAX_PAGE_TEXT = 100_000
MAX_RESULTS = 2
MAX_RESULT_CHARS = 1600
OPERATION = "agent.document.search"
TOOL = "document.search"
RETRIEVAL_PATH = Path("/opt/retrieval.py")


def _load_retriever():
    spec = importlib.util.spec_from_file_location("sovereign_retrieval", RETRIEVAL_PATH)
    if spec is None or spec.loader is None:
        raise ValueError("retrieval implementation unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.retrieve


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def main() -> int:
    key = Path("/run/runner-key").read_bytes()
    if len(key) < 32:
        return 2
    raw = sys.stdin.buffer.read(MAX_INPUT + 1)
    if len(raw) > MAX_INPUT:
        return 2
    try:
        wire = json.loads(raw)
        signature = wire.pop("signature")
        expected = hmac.digest(key, canonical(wire), "sha256").hex()
        if not isinstance(signature, str) or not hmac.compare_digest(signature, expected):
            return 2
        issued_at = wire.get("issued_at")
        nonce = wire.get("nonce")
        if (
            wire.get("operation_id") != OPERATION
            or not isinstance(issued_at, int)
            or isinstance(issued_at, bool)
            or abs(time.time() - issued_at) > 10
            or not isinstance(nonce, str)
            or not re.fullmatch(r"[a-f0-9]{32}", nonce)
        ):
            return 2
        request = wire["request"]
        if (
            request.get("gateway_id") != "sovereign-control-plane-v1"
            or request.get("policy_outcome") != "allowed"
            or request.get("action") != "tool.document.search"
            or request.get("tool_id") != TOOL
        ):
            return 2
        args = request["arguments"]
        query = args.get("query")
        document_id = request["document_id"]
        pages = request["pages"]
        if (
            not isinstance(query, str)
            or not 3 <= len(query) <= 1000
            or not isinstance(document_id, str)
            or not re.fullmatch(r"[A-Fa-f0-9-]{36}", document_id)
            or not isinstance(pages, list)
            or not 1 <= len(pages) <= MAX_PAGES
            or request.get("resource_id") != document_id
            or not isinstance(request.get("request_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", request["request_id"])
            or request.get("principal_id") in (None, "")
            or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", str(request.get("principal_id", "")))
            or not re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", str(request.get("policy_version", "")))
            or not re.fullmatch(r"[a-f0-9]{64}", str(request.get("argument_digest", "")))
        ):
            return 2
        digest = hashlib.sha256(canonical({"tool_id": TOOL, **args})).hexdigest()
        if not hmac.compare_digest(str(request.get("argument_digest", "")), digest):
            return 2
        parsed_pages = []
        for expected_page, page in enumerate(pages, start=1):
            if not isinstance(page, dict) or not isinstance(page.get("text"), str):
                return 2
            page_number = page.get("page_number")
            text = page["text"]
            if (
                not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number != expected_page
                or len(text.encode("utf-8")) > MAX_PAGE_TEXT
            ):
                return 2
            parsed_pages.append(SimpleNamespace(page_number=page_number, text=text))
        document = SimpleNamespace(pages=parsed_pages)
        retrieved = _load_retriever()(
            document_id, document, query, limit=MAX_RESULTS, max_chars=MAX_RESULT_CHARS
        )
        hits = [
            {
                "evidence_id": hit.evidence_id,
                "document_id": hit.document_id,
                "page_number": hit.page_number,
                "text": hit.text,
                "score": hit.score,
            }
            for hit in retrieved
        ]
        response: dict[str, object] = {
            "tool_id": TOOL,
            "request_id": request["request_id"],
            "evidence": hits,
        }
        response_sig = hmac.digest(key, canonical(response), "sha256").hex()
        output = canonical({"response": response, "signature": response_sig})
        if len(output) > MAX_OUTPUT:
            return 2
        sys.stdout.buffer.write(output)
        return 0
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
