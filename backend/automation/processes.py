"""System and process information — read-only.

There is deliberately no "kill any process" tool here. Terminating a program is
reachable only through `close_application`, which resolves a known application
and escalates to LEVEL 2 when forced.
"""

from __future__ import annotations

import asyncio
import platform
import shutil
import time
from typing import Any

from pydantic import BaseModel, Field

from automation.registry import ToolResult, registry, timed
from automation.screen import observer
from security.risk_classifier import RiskLevel

try:
    import psutil  # type: ignore

    _PSUTIL_OK = True
except Exception:  # noqa: BLE001
    _PSUTIL_OK = False

_CACHE: dict[str, Any] = {"static": None, "gpu": None, "gpu_at": 0.0}


def _static_info() -> dict[str, Any]:
    if _CACHE["static"] is None:
        _CACHE["static"] = {
            "os": f"{platform.system()} {platform.release()}",
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "hostname": platform.node(),
            "cpu_cores_physical": psutil.cpu_count(logical=False) if _PSUTIL_OK else None,
            "cpu_cores_logical": psutil.cpu_count(logical=True) if _PSUTIL_OK else None,
        }
    return dict(_CACHE["static"])


def _gpu_info() -> dict[str, Any]:
    """Best-effort GPU read via nvidia-smi. Cached for 15s."""
    now = time.time()
    if _CACHE["gpu"] is not None and now - _CACHE["gpu_at"] < 15:
        return _CACHE["gpu"]

    info: dict[str, Any] = {"available": False}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            import subprocess

            out = subprocess.run(  # noqa: S603 - fixed argv, resolved binary, no shell
                [
                    smi,
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                shell=False,
            )
            if out.returncode == 0 and out.stdout.strip():
                name, util, used, total, temp = (
                    p.strip() for p in out.stdout.strip().splitlines()[0].split(",")
                )
                info = {
                    "available": True,
                    "name": name,
                    "utilisation_percent": float(util),
                    "memory_used_mb": float(used),
                    "memory_total_mb": float(total),
                    "temperature_c": float(temp),
                }
        except Exception:  # noqa: BLE001 - GPU info is optional
            info = {"available": False}

    _CACHE["gpu"] = info
    _CACHE["gpu_at"] = now
    return info


def collect_system_stats(include_gpu: bool = True) -> dict[str, Any]:
    """Snapshot of machine health. Safe to call frequently."""
    stats: dict[str, Any] = {"static": _static_info()}

    if _PSUTIL_OK:
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage("C:\\" if platform.system() == "Windows" else "/")
        stats.update(
            {
                "cpu_percent": psutil.cpu_percent(interval=0.1),
                "cpu_per_core": psutil.cpu_percent(interval=0.0, percpu=True),
                "memory": {
                    "total_gb": round(memory.total / 1024**3, 2),
                    "used_gb": round(memory.used / 1024**3, 2),
                    "available_gb": round(memory.available / 1024**3, 2),
                    "percent": memory.percent,
                },
                "disk": {
                    "total_gb": round(disk.total / 1024**3, 1),
                    "free_gb": round(disk.free / 1024**3, 1),
                    "percent": disk.percent,
                },
                "process_count": len(psutil.pids()),
                "boot_time": psutil.boot_time(),
            }
        )
    else:
        stats["error"] = "psutil is not available"

    if include_gpu:
        stats["gpu"] = _gpu_info()

    return stats


def top_processes(limit: int = 10, sort_by: str = "memory") -> list[dict[str, Any]]:
    if not _PSUTIL_OK:
        return []
    rows: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent"]):
        try:
            mem = proc.info.get("memory_info")
            rows.append(
                {
                    "pid": proc.info["pid"],
                    "name": proc.info["name"],
                    "memory_mb": round(mem.rss / 1024**2, 1) if mem else 0.0,
                    "cpu_percent": proc.info.get("cpu_percent") or 0.0,
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    key = "cpu_percent" if sort_by == "cpu" else "memory_mb"
    rows.sort(key=lambda r: r[key], reverse=True)
    return rows[:limit]


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------


class SystemInfoParams(BaseModel):
    include_gpu: bool = Field(default=True)
    include_processes: bool = Field(default=False)


@registry.register(
    "get_system_info",
    description="Read CPU, memory, disk and GPU statistics",
    params_model=SystemInfoParams,
    permission_level=RiskLevel.SAFE,
    category="system",
    example="get_system_info({})",
)
async def _get_system_info(params: SystemInfoParams) -> ToolResult:
    async def run() -> ToolResult:
        stats = await asyncio.to_thread(collect_system_stats, params.include_gpu)
        if params.include_processes:
            stats["top_processes"] = await asyncio.to_thread(top_processes, 10, "memory")

        cpu = stats.get("cpu_percent")
        mem = stats.get("memory", {}).get("percent")
        message = f"CPU {cpu}% · memory {mem}%"
        gpu = stats.get("gpu", {})
        if gpu.get("available"):
            message += f" · GPU {gpu['name']} at {gpu['utilisation_percent']}%"

        return ToolResult(success=True, message=message, data=stats)

    return await timed(run)


class ProcessListParams(BaseModel):
    limit: int = Field(default=10, ge=1, le=50)
    sort_by: str = Field(default="memory", description="memory | cpu")


@registry.register(
    "list_processes",
    description="List the heaviest running processes",
    params_model=ProcessListParams,
    permission_level=RiskLevel.SAFE,
    category="system",
    example='list_processes({"limit": 10, "sort_by": "memory"})',
)
async def _list_processes(params: ProcessListParams) -> ToolResult:
    async def run() -> ToolResult:
        rows = await asyncio.to_thread(top_processes, params.limit, params.sort_by)
        if not rows:
            return ToolResult.fail("process information is unavailable")
        return ToolResult(
            success=True,
            message=f"Top {len(rows)} processes by {params.sort_by}",
            data={"processes": rows},
        )

    return await timed(run)


class ProcessRunningParams(BaseModel):
    name: str = Field(description="Process or executable name, e.g. 'chrome.exe'")


@registry.register(
    "is_process_running",
    description="Check whether a named process is currently running",
    params_model=ProcessRunningParams,
    permission_level=RiskLevel.SAFE,
    category="system",
    example='is_process_running({"name": "code.exe"})',
)
async def _is_process_running(params: ProcessRunningParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PSUTIL_OK:
            return ToolResult.fail("psutil is not available")
        needle = params.name.strip().lower().removesuffix(".exe")

        def _scan() -> list[dict[str, Any]]:
            hits: list[dict[str, Any]] = []
            for proc in psutil.process_iter(["pid", "name"]):
                try:
                    name = (proc.info["name"] or "").lower()
                    if needle and needle in name:
                        hits.append({"pid": proc.info["pid"], "name": proc.info["name"]})
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            return hits

        matches = await asyncio.to_thread(_scan)
        return ToolResult(
            success=True,
            message=(
                f"{params.name} is running ({len(matches)} process"
                f"{'es' if len(matches) != 1 else ''})"
                if matches
                else f"{params.name} is not running"
            ),
            data={"running": bool(matches), "matches": matches[:10]},
        )

    return await timed(run)


class ActiveWindowParams(BaseModel):
    pass


@registry.register(
    "get_active_window",
    description="Report which window is currently in the foreground",
    params_model=ActiveWindowParams,
    permission_level=RiskLevel.SAFE,
    category="system",
    example="get_active_window({})",
)
async def _get_active_window(params: ActiveWindowParams) -> ToolResult:
    async def run() -> ToolResult:
        window = await observer.active_window()
        return ToolResult(
            success=True,
            message=f"{window.process_name or 'unknown'} — '{window.title or 'untitled'}'",
            data=window.to_dict(),
        )

    return await timed(run)
