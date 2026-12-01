from __future__ import annotations

import asyncio

import pytest

from core.control_plane import connectivity


class FakeProcess:
    def __init__(self, output: bytes, returncode: int | None = 0) -> None:
        self.output = output
        self.returncode = returncode
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        return self.output, b""

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int | None:
        return self.returncode


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (b"wifi:connected\n", "connected_wifi"),
        (b"ethernet:connected\nwifi:disconnected\n", "connected_ethernet"),
        (b"wifi:disconnected\nethernet:unavailable\n", "disconnected"),
        (b"loopback:connected\nwifi:disconnected\n", "disconnected"),
        (b"malformed\n", "unknown"),
        (None, "unknown"),
    ],
)
def test_network_link_state_is_derived_from_networkmanager_device_status(
    output: bytes | None, expected: str
) -> None:
    assert connectivity._parse_link_state(output) == expected


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (b"full\n", "available"),
        (b"none\n", "no_internet"),
        (b"limited\n", "no_internet"),
        (b"portal\n", "no_internet"),
        (b"unknown\n", "unknown"),
        (None, "unknown"),
    ],
)
def test_internet_availability_is_independent_of_link_state(
    output: bytes | None, expected: str
) -> None:
    assert connectivity._parse_internet_state(output) == expected


def test_networkmanager_status_uses_device_and_connectivity_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(connectivity.shutil, "which", lambda _: "/usr/bin/nmcli")
    outputs = {
        ("-t", "-e", "no", "-f", "TYPE,STATE", "device", "status"): b"wifi:connected\n",
        ("-t", "-f", "CONNECTIVITY", "networking"): b"none\n",
    }

    async def create_process(*args: str, **kwargs: object) -> FakeProcess:
        assert args[0] == "/usr/bin/nmcli"
        assert kwargs["env"] == {"LC_ALL": "C"}
        return FakeProcess(outputs[args[1:]])

    monkeypatch.setattr(connectivity.asyncio, "create_subprocess_exec", create_process)
    result = asyncio.run(connectivity.network_manager_status())
    assert result.network_connection == "connected_wifi"
    assert result.internet_connectivity == "no_internet"


def test_missing_networkmanager_returns_unknown_without_connectivity_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(connectivity.shutil, "which", lambda _: None)
    result = asyncio.run(connectivity.network_manager_status())
    assert result.network_connection == "unknown"
    assert result.internet_connectivity == "unknown"


def test_networkmanager_command_timeout_is_bounded_and_returns_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(connectivity.shutil, "which", lambda _: "/usr/bin/nmcli")
    process = FakeProcess(b"wifi:connected\n", returncode=None)
    monkeypatch.setattr(
        connectivity.asyncio,
        "create_subprocess_exec",
        lambda *args, **kwargs: asyncio.sleep(0, result=process),
    )

    async def timeout(awaitable: object, *, timeout: float) -> None:
        assert timeout == connectivity.NETWORK_MANAGER_TIMEOUT_SECONDS
        if hasattr(awaitable, "close"):
            awaitable.close()
        raise TimeoutError

    monkeypatch.setattr(connectivity.asyncio, "wait_for", timeout)
    assert asyncio.run(connectivity._run_nmcli("-t", "-f", "TYPE,STATE", "device")) is None
    assert process.killed


def test_unavailable_networkmanager_system_bus_returns_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(connectivity.shutil, "which", lambda _: "/usr/bin/nmcli")

    async def unavailable(*args: object, **kwargs: object) -> None:
        raise OSError("system bus unavailable")

    monkeypatch.setattr(connectivity.asyncio, "create_subprocess_exec", unavailable)
    result = asyncio.run(connectivity.network_manager_status())
    assert result.network_connection == "unknown"
    assert result.internet_connectivity == "unknown"
