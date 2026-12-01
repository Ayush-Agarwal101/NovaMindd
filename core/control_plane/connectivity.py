"""Read NetworkManager's host link and Internet connectivity classifications.

SovereignAI does not initiate an external connection. NetworkManager performs its
configured connectivity check independently; this module reads only its local
device and connectivity classifications over the system bus.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from dataclasses import dataclass
from typing import Literal

NETWORK_MANAGER_TIMEOUT_SECONDS = 1.5

LinkState = Literal["connected_wifi", "connected_ethernet", "disconnected", "unknown"]
InternetState = Literal["available", "no_internet", "unknown"]


@dataclass(frozen=True, slots=True)
class NetworkStatus:
    network_connection: LinkState
    internet_connectivity: InternetState


async def network_manager_status() -> NetworkStatus:
    """Return independently determined link type and Internet availability.

    Missing NetworkManager, an unavailable system bus, malformed output and
    timeouts become `unknown`; only explicit disconnected/none classifications
    become disconnected/no Internet.
    """
    device_output, connectivity_output = await asyncio.gather(
        _run_nmcli("-t", "-e", "no", "-f", "TYPE,STATE", "device", "status"),
        _run_nmcli("-t", "-f", "CONNECTIVITY", "networking"),
    )
    return NetworkStatus(
        network_connection=_parse_link_state(device_output),
        internet_connectivity=_parse_internet_state(connectivity_output),
    )


async def _run_nmcli(*arguments: str) -> bytes | None:
    nmcli = shutil.which("nmcli")
    if nmcli is None:
        return None
    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.create_subprocess_exec(
            nmcli,
            *arguments,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env={"LC_ALL": "C"},
        )
        stdout, _ = await asyncio.wait_for(
            process.communicate(), timeout=NETWORK_MANAGER_TIMEOUT_SECONDS
        )
    except TimeoutError:
        await _stop_process(process)
        return None
    except asyncio.CancelledError:
        await _stop_process(process)
        raise
    except (OSError, subprocess.SubprocessError):
        await _stop_process(process)
        return None
    if process.returncode != 0 or len(stdout) > 4096:
        return None
    return stdout


async def _stop_process(process: asyncio.subprocess.Process | None) -> None:
    if process is None or process.returncode is not None:
        return
    process.kill()
    await process.wait()


def _parse_link_state(output: bytes | None) -> LinkState:
    if output is None:
        return "unknown"
    try:
        rows = [line.decode("utf-8").split(":", maxsplit=1) for line in output.splitlines()]
    except UnicodeDecodeError:
        return "unknown"
    if any(len(row) != 2 or not row[0] or not row[1] for row in rows):
        return "unknown"
    connected_types = {
        device_type
        for device_type, state in rows
        if device_type != "loopback"
        and (state == "connected" or state.startswith("connected "))
    }
    if "ethernet" in connected_types:
        return "connected_ethernet"
    if "wifi" in connected_types:
        return "connected_wifi"
    if connected_types:
        return "unknown"
    # An empty, successful device list is an available NetworkManager with no
    # connected device; unavailable NetworkManager has already returned None.
    return "disconnected"


def _parse_internet_state(output: bytes | None) -> InternetState:
    if output is None:
        return "unknown"
    value = output.strip()
    if value == b"full":
        return "available"
    if value in {b"none", b"limited", b"portal"}:
        return "no_internet"
    return "unknown"
