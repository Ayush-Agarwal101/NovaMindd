from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pymupdf
import pytest

from apps.api.sovereign_api.config import Settings
from apps.api.sovereign_api.main import create_app
from core.document_ai.pdf import PDFInputError
from core.document_ai.sandboxed_pdf import SandboxedPDFParser
from core.sandbox.bubblewrap import BubblewrapRunner, OperationProfile, SandboxError
from core.sandbox.protocol import AuthenticatedRunnerClient
from tests.helpers import TEST_TOKEN, SyncASGITestClient, make_pdf


def run(coro):
    return asyncio.run(coro)


def test_bubblewrap_hides_host_filesystem_and_network_and_bounds_tmpfs(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("SOVEREIGN_TEST_SECRET", "host-only-secret")
    outside_secret = tmp_path / "host-secret.txt"
    outside_secret.write_text("never visible", encoding="utf-8")
    worker = tmp_path / "probe.py"
    worker.write_text(
        f"""import json, os, pathlib, socket, subprocess
secret = {str(outside_secret)!r}
p = pathlib.Path('/tmp/sandbox-only')
p.write_text('inside')
s = socket.socket()
s.settimeout(1)
try:
    net = s.connect_ex(('1.1.1.1', 80)) == 0
except OSError:
    net = False
try:
    nested_userns = subprocess.run(
        ['/usr/bin/unshare', '--user', 'true'], stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=2
    ).returncode == 0
except Exception:
    nested_userns = False
try:
    pathlib.Path('/opt/worker.py').write_text('altered')
    worker_writable = True
except OSError:
    worker_writable = False
result = {{
    'host_secret': pathlib.Path(secret).exists(),
    'etc': pathlib.Path('/etc/passwd').exists(),
    'net': net,
    'tmp': p.exists(),
    'root': os.getuid() == 0,
    'inherited_secret': os.environ.get('SOVEREIGN_TEST_SECRET') is not None,
    'nested_userns': nested_userns,
    'worker_writable': worker_writable,
}}
print(json.dumps(result))
""",
        encoding="utf-8",
    )
    profile = OperationProfile("security.probe", worker, timeout_seconds=5, cpu_seconds=4)

    runner = BubblewrapRunner((profile,))
    try:
        output = run(runner.run("security.probe", b"{}"))
    except SandboxError as exc:
        pytest.fail(f"{exc.code}: {exc.diagnostic}")
    result = json.loads(output)

    assert result == {
        "host_secret": False,
        "etc": False,
        "net": False,
        "tmp": True,
        "root": False,
        "inherited_secret": False,
        "nested_userns": False,
        "worker_writable": False,
    }
    assert outside_secret.read_text(encoding="utf-8") == "never visible"


def test_registered_operation_timeout_and_unknown_operation_fail_closed(tmp_path: Path) -> None:
    worker = tmp_path / "loop.py"
    worker.write_text("while True: pass\n", encoding="utf-8")
    runner = BubblewrapRunner(
        (OperationProfile("test.loop", worker, timeout_seconds=1, cpu_seconds=10),)
    )

    with pytest.raises(SandboxError, match="operation_not_registered"):
        run(runner.run("unregistered", b""))
    with pytest.raises(SandboxError, match="operation_timeout"):
        run(runner.run("test.loop", b""))


def test_sandbox_enforces_memory_tmpfs_and_output_limits(tmp_path: Path) -> None:
    memory_worker = tmp_path / "memory.py"
    memory_worker.write_text(
        "try:\n    bytearray(512 * 1024 * 1024)\n    status = 'allocated'\n"
        "except MemoryError:\n    status = 'limited'\nprint(status)\n",
        encoding="utf-8",
    )
    memory_profile = OperationProfile(
        "test.memory", memory_worker, memory_bytes=128 * 1024 * 1024, process_limit=8
    )
    memory_output = run(BubblewrapRunner((memory_profile,)).run("test.memory", b""))
    assert memory_output.strip() == b"limited"

    disk_worker = tmp_path / "disk.py"
    disk_worker.write_text(
        "try:\n    open('/tmp/large', 'wb').write(b'x' * 2_000_000)\n"
        "    status = 'written'\nexcept OSError:\n    status = 'limited'\nprint(status)\n",
        encoding="utf-8",
    )
    disk_profile = OperationProfile("test.disk", disk_worker, tmpfs_bytes=1024 * 1024)
    disk_output = run(BubblewrapRunner((disk_profile,)).run("test.disk", b""))
    assert disk_output.strip() == b"limited"

    output_worker = tmp_path / "output.py"
    output_worker.write_text("print('x' * 10_000)\n", encoding="utf-8")
    output_profile = OperationProfile(
        "test.output", output_worker, max_output_bytes=1024, timeout_seconds=5
    )
    with pytest.raises(SandboxError, match="operation_output_limit_exceeded"):
        run(BubblewrapRunner((output_profile,)).run("test.output", b""))

    process_worker = tmp_path / "processes.py"
    process_worker.write_text(
        "import json, subprocess\nchildren = []\nlimited = False\n"
        "try:\n    for _ in range(64):\n"
        "        children.append(subprocess.Popen(['/usr/bin/sleep', '0.2']))\n"
        "except OSError:\n    limited = True\n"
        "for child in children:\n    child.wait()\n"
        "print(json.dumps({'count': len(children), 'limited': limited}))\n",
        encoding="utf-8",
    )
    process_profile = OperationProfile(
        "test.processes", process_worker, process_limit=8, timeout_seconds=5
    )
    process_result = json.loads(
        run(BubblewrapRunner((process_profile,)).run("test.processes", b""))
    )
    assert process_result["limited"] is True
    assert process_result["count"] < 64

    cpu_worker = tmp_path / "cpu.py"
    cpu_worker.write_text("while True: pass\n", encoding="utf-8")
    cpu_profile = OperationProfile("test.cpu", cpu_worker, cpu_seconds=1, timeout_seconds=5)
    with pytest.raises(SandboxError, match="operation_exit_152"):
        run(BubblewrapRunner((cpu_profile,)).run("test.cpu", b""))


def test_pdf_extraction_runs_inside_registered_sandbox_and_preserves_pages() -> None:
    parser = SandboxedPDFParser()

    try:
        parsed = run(
            parser.parse(
                make_pdf(["Pump interval is thirty days.", "Valve pressure is twelve bar."]), 10
            )
        )
    except PDFInputError as exc:
        cause = exc.__cause__
        pytest.fail(f"{exc.code}: {getattr(cause, 'diagnostic', None)}")

    assert parsed.page_count == 2
    assert [page.page_number for page in parsed.pages] == [1, 2]
    assert "thirty days" in parsed.pages[0].text
    assert "twelve bar" in parsed.pages[1].text


def test_scanned_pdf_uses_local_ocr_or_fails_closed_with_page_attribution() -> None:
    document = pymupdf.open()
    source_page = document.new_page()
    source_page.insert_text((72, 120), "Scanned inspection interval: 45 days.", fontsize=24)
    image = source_page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
    scanned_page = document.new_page()
    scanned_page.insert_image(scanned_page.rect, pixmap=image)
    content = document.tobytes()
    document.close()

    parser = SandboxedPDFParser()
    try:
        parsed = run(parser.parse(content, 10))
    except PDFInputError as exc:
        if exc.code != "ocr_unavailable":
            pytest.fail(f"{exc.code}: {exc}")
        assert not Path("/usr/bin/tesseract").exists()
        return

    assert parsed.page_count == 2
    assert parsed.pages[0].page_number == 1
    assert "45 days" in parsed.pages[0].text
    assert parsed.pages[0].extraction_method == "text"
    assert parsed.pages[1].page_number == 2
    assert "45 days" in parsed.pages[1].text
    assert parsed.pages[1].extraction_method == "ocr"
    assert parsed.pages[1].ocr_confidence is not None
    assert 0 <= parsed.pages[1].ocr_confidence <= 1


def test_supported_image_document_uses_the_same_sandboxed_ocr_path() -> None:
    source = pymupdf.open()
    page = source.new_page()
    page.insert_textbox(
        pymupdf.Rect(70, 80, 540, 700),
        "Image instruction: inspect valve every 60 days.",
        fontsize=24,
    )
    image = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).tobytes("png")
    source.close()

    parsed = run(SandboxedPDFParser().parse(image, 10))

    assert parsed.page_count == 1
    assert parsed.pages[0].page_number == 1
    assert parsed.pages[0].extraction_method == "ocr"
    assert "60 days" in parsed.pages[0].text


def test_unreadable_scanned_upload_is_not_stored(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "private-data")
    document = pymupdf.open()
    document.new_page()
    content = document.tobytes()
    document.close()
    app = create_app(settings, api_token=TEST_TOKEN)
    client = SyncASGITestClient(app)

    response = client.post(
        "/api/documents",
        files={"file": ("blank-scan.pdf", content, "application/pdf")},
    )
    listed = client.get("/api/documents")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "no_extractable_text"
    assert listed.status_code == 200
    assert listed.json() == []
    data_root = settings.data_dir
    assert not any(
        path.is_dir() and len(path.name) == 36 and path.name.count("-") == 4
        for path in data_root.iterdir()
    )


def test_later_ocr_limit_failure_does_not_store_earlier_digital_pages(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "private-data")
    document = pymupdf.open()
    digital = document.new_page()
    digital.insert_text((72, 72), "Digital first page: Pump A.")
    document.new_page(width=3000, height=3000)
    content = document.tobytes()
    document.close()
    client = SyncASGITestClient(create_app(settings, api_token=TEST_TOKEN))

    response = client.post(
        "/api/documents",
        files={"file": ("mixed-limit-failure.pdf", content, "application/pdf")},
    )
    listed = client.get("/api/documents")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "ocr_failed"
    assert listed.status_code == 200
    assert listed.json() == []
    assert not any(
        path.is_dir() and len(path.name) == 36 and path.name.count("-") == 4
        for path in settings.data_dir.iterdir()
    )


def test_sandboxed_pdf_parser_returns_explicit_failure_for_unavailable_enforcement() -> None:
    parser = SandboxedPDFParser()
    parser.runner.bubblewrap = Path("/missing/bwrap")

    with pytest.raises(PDFInputError) as exc_info:
        run(parser.parse(make_pdf(["data"]), 10))

    assert exc_info.value.code == "sandbox_unavailable"


def test_authenticated_upload_uses_sandbox_and_records_authorization(tmp_path: Path) -> None:
    app = create_app(
        Settings(data_dir=tmp_path / "private-data"),
        api_token=TEST_TOKEN,
    )
    client = SyncASGITestClient(app)

    response = client.post(
        "/api/documents",
        files={
            "file": (
                "sandboxed.pdf",
                make_pdf(["Pump inspection interval is thirty days."]),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201
    events = (tmp_path / "private-data" / "audit" / "events.jsonl").read_text().splitlines()
    event = json.loads(events[-1])
    assert event["action"] == "document.ingest"
    assert event["outcome"] == "allowed"


def test_authenticated_gateway_search_is_hmac_bound_and_runner_fails_closed() -> None:
    document_id = "11345678-1234-5678-1234-567812345678"
    arguments = {"query": "pump maintenance"}
    argument_digest = hashlib.sha256(
        json.dumps(
            {"tool_id": "document.search", **arguments},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    request = {
        "gateway_id": "sovereign-control-plane-v1",
        "request_id": "runner-test-1",
        "principal_id": "osuid:1000",
        "action": "tool.document.search",
        "resource_id": document_id,
        "argument_digest": argument_digest,
        "policy_version": "test-v1",
        "policy_outcome": "allowed",
        "tool_id": "document.search",
        "arguments": arguments,
        "document_id": document_id,
        "pages": [
            {"page_number": 1, "text": "Pump maintenance interval is thirty days."},
            {"page_number": 2, "text": "Valve pressure is twelve bar."},
        ],
    }
    profile = OperationProfile(
        "agent.document.search",
        Path(__file__).parents[1] / "core" / "agents" / "search_worker.py",
        mounts=(
            (Path(__file__).parents[1] / "core" / "retrieval" / "search.py", "/opt/retrieval.py"),
        ),
        timeout_seconds=5,
        cpu_seconds=4,
    )
    key = b"test-secret-key-material-32-bytes"
    runner = BubblewrapRunner((profile,), authentication_key=key)
    client = AuthenticatedRunnerClient(runner, key)
    try:
        response = json.loads(run(client.execute(profile.operation_id, request)))
    except SandboxError as exc:
        pytest.fail(f"{exc.code}: {exc.diagnostic}")
    assert response["request_id"] == "runner-test-1"
    assert response["evidence"][0]["document_id"] == document_id
    assert response["evidence"][0]["page_number"] == 1

    request["policy_outcome"] = "denied"
    with pytest.raises(SandboxError, match="operation_exit_2"):
        run(client.execute(profile.operation_id, request))
