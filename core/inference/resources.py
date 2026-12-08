"""Best-effort local host resource telemetry for the inference router."""

from __future__ import annotations

import asyncio
import csv
import os
import shutil
from dataclasses import dataclass
from io import StringIO
from pathlib import Path


@dataclass(frozen=True, slots=True)
class HostResources:
    gpu_name: str | None = None
    gpu_total_mib: int | None = None
    gpu_free_mib: int | None = None
    gpu_status: str = "unavailable"
    ram_total_mib: int | None = None
    ram_available_mib: int | None = None
    ram_status: str = "unavailable"


@dataclass(frozen=True, slots=True)
class ResourceBudget:
    mode: str
    reserve_mib: int
    configured_budget_mib: int | None
    effective_budget_mib: int | None
    available_vram_mib: int | None
    gpu_name: str | None
    gpu_total_mib: int | None
    gpu_free_mib: int | None
    gpu_status: str
    ram_total_mib: int | None
    ram_available_mib: int | None
    ram_status: str


def parse_nvidia_smi_csv(output: str) -> tuple[str, int, int] | None:
    """Parse all reported GPUs; missing or malformed telemetry stays unavailable."""
    try:
        rows = list(csv.reader(StringIO(output), skipinitialspace=True))
        if not rows:
            return None
        names: list[str] = []
        total_mib = 0
        free_mib = 0
        for row in rows:
            if len(row) != 3:
                return None
            name, total_text, free_text = (item.strip() for item in row)
            total = int(total_text)
            free = int(free_text)
            if not name or total <= 0 or free < 0 or free > total:
                return None
            names.append(name)
            total_mib += total
            free_mib += free
        return ", ".join(names), total_mib, free_mib
    except (csv.Error, ValueError, TypeError):
        return None


def read_host_ram() -> tuple[int, int] | None:
    """Return total and currently available physical RAM where the OS exposes it."""
    try:
        values: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            key, _, value = line.partition(":")
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(value.strip().split()[0]) // 1024
        total, available = values["MemTotal"], values["MemAvailable"]
        if total <= 0 or not 0 <= available <= total:
            return None
        return total, available
    except (OSError, KeyError, ValueError, IndexError):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_pages = os.sysconf("SC_PHYS_PAGES")
            available_pages = os.sysconf("SC_AVPHYS_PAGES")
            total = total_pages * page_size // (1024 * 1024)
            available = available_pages * page_size // (1024 * 1024)
            if total > 0 and 0 <= available <= total:
                return total, available
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        return None


async def detect_host_resources() -> HostResources:
    """Refresh GPU and RAM telemetry; unavailable fields are represented as None."""
    gpu_name = None
    gpu_total = None
    gpu_free = None
    gpu_status = "unavailable"
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=2)
            parsed = parse_nvidia_smi_csv(stdout.decode("utf-8", errors="strict"))
            if process.returncode == 0 and parsed is not None:
                gpu_name, gpu_total, gpu_free = parsed
                gpu_status = "available"
            else:
                gpu_status = "unavailable"
        except (OSError, UnicodeDecodeError, TimeoutError, ValueError):
            if process is not None and process.returncode is None:
                process.kill()
                await process.wait()
    ram = read_host_ram()
    return HostResources(
        gpu_name=gpu_name,
        gpu_total_mib=gpu_total,
        gpu_free_mib=gpu_free,
        gpu_status=gpu_status,
        ram_total_mib=ram[0] if ram else None,
        ram_available_mib=ram[1] if ram else None,
        ram_status="available" if ram else "unavailable",
    )


def resolve_resource_budget(
    resources: HostResources,
    *,
    mode: str,
    reserve_mib: int,
    manual_budget_mib: int,
) -> ResourceBudget:
    """Calculate a budget without manufacturing capacity when GPU telemetry is absent."""
    effective = None
    configured = manual_budget_mib if mode == "manual" else None
    if resources.gpu_status == "available" and resources.gpu_total_mib is not None:
        safe_total = max(0, resources.gpu_total_mib - reserve_mib)
        effective = (
            min(manual_budget_mib, safe_total) if mode == "manual" else safe_total
        )
    return ResourceBudget(
        mode=mode,
        reserve_mib=reserve_mib,
        configured_budget_mib=configured,
        effective_budget_mib=effective,
        available_vram_mib=resources.gpu_free_mib,
        gpu_name=resources.gpu_name,
        gpu_total_mib=resources.gpu_total_mib,
        gpu_free_mib=resources.gpu_free_mib,
        gpu_status=resources.gpu_status,
        ram_total_mib=resources.ram_total_mib,
        ram_available_mib=resources.ram_available_mib,
        ram_status=resources.ram_status,
    )
