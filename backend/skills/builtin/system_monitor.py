"""System Monitor skill (phase 13, step 16). Read-only.

CPU, RAM, GPU, VRAM, disk and process state, from the existing
`get_system_info` and `list_processes` tools.

The GPU section is the part worth being careful about. `get_system_info`
returns `{"available": false}` when there is no readable GPU, and this skill
passes that through as `available: false` rather than filling in zeros. A
dashboard showing "GPU: 0%" for a machine with no readable GPU is not a
measurement, it is a lie with a plausible shape — and the whole point of the
verification layer is not doing that.

Declares no permissions. Both tools are level 0 observation, and giving a
read-only skill a permission prompt would train the user to click through the
prompts that do matter.
"""

from __future__ import annotations

from typing import Any

from skills.base import Skill
from skills.context import SkillContext


class SystemMonitorSkill(Skill):
    MANIFEST = {
        "name": "system-monitor",
        "version": "1.0.0",
        "description": "Read CPU, memory, disk, GPU and process state. Read-only.",
        "kind": "python",
        "entry_point": "skills.builtin.system_monitor:SystemMonitorSkill",
        "permissions": [],
        "tools": ["get_system_info", "list_processes"],
        "dependencies": [],
        "nexus_version": ">=1.0",
        "limits": {"max_runtime_seconds": 30, "max_tool_calls": 4},
        "author": "Nexus",
    }

    async def run(self, ctx: SkillContext) -> dict[str, Any]:
        include_processes = bool(ctx.inputs.get("include_processes", True))
        limit = max(1, min(int(ctx.inputs.get("limit", 10) or 10), 50))

        info = await ctx.call_tool("get_system_info", include_gpu=True)
        if not info:
            return {"available": False, "detail": f"could not read system state: {info.error}"}

        data = info.data or {}
        gpu = data.get("gpu") or {}
        gpu_available = bool(gpu.get("available"))

        processes: list[dict[str, Any]] = []
        if include_processes:
            listing = await ctx.call_tool("list_processes", limit=limit, sort_by="memory")
            for entry in (listing.data.get("processes") if listing else None) or []:
                if isinstance(entry, dict):
                    processes.append(
                        {
                            "name": str(entry.get("name", ""))[:80],
                            "pid": entry.get("pid"),
                            "memory_mb": entry.get("memory_mb"),
                            "cpu_percent": entry.get("cpu_percent"),
                        }
                    )

        return {
            "available": True,
            "cpu": {
                "percent": data.get("cpu_percent"),
                "cores_physical": (data.get("static") or {}).get("cpu_cores_physical"),
                "cores_logical": (data.get("static") or {}).get("cpu_cores_logical"),
            },
            "memory": data.get("memory") or {},
            "disk": data.get("disk") or {},
            # Passed through exactly as reported. No substituted zeros.
            "gpu": {
                "available": gpu_available,
                **({k: v for k, v in gpu.items() if k != "available"} if gpu_available else {}),
                **({} if gpu_available else {"detail": "no readable GPU on this machine"}),
            },
            "process_count": data.get("process_count"),
            "processes": processes,
            "os": (data.get("static") or {}).get("os", ""),
        }

    async def verify(self, ctx: SkillContext, output: dict[str, Any]) -> dict[str, Any]:
        if not output.get("available"):
            return {"method": "read_back", "verdict": "fail", "detail": "no system state was read"}
        # A real reading has a numeric CPU percentage. Absence means the tool
        # returned a shape we did not expect, which is uncertain, not a pass.
        cpu = (output.get("cpu") or {}).get("percent")
        if not isinstance(cpu, (int, float)):
            return {
                "method": "read_back",
                "verdict": "uncertain",
                "detail": "system state was returned without a CPU reading",
            }
        return {
            "method": "read_back",
            "verdict": "pass",
            "detail": f"CPU {cpu}%, GPU {'present' if (output.get('gpu') or {}).get('available') else 'unavailable'}",
        }
