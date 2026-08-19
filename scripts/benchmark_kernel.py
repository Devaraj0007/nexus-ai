"""Kernel performance benchmark (phase 15, step 21).

Measures the kernel pipeline and prints what it measured. Nothing here is
estimated: a measurement that could not be taken is reported as unavailable
rather than filled in with a plausible number.

    .venv\\Scripts\\python.exe scripts\\benchmark_kernel.py
    .venv\\Scripts\\python.exe scripts\\benchmark_kernel.py --repeat 30
    .venv\\Scripts\\python.exe scripts\\benchmark_kernel.py --json report.json

What is measured, and what each number means:

``resolve``       one capability resolved against the four registries
``gate``          one step through the policy gate (registry, schema, classifier)
``preflight``     a whole three-step plan gated before anything runs
``transition``    one state-machine transition, recorded on the timeline
``pipeline``      a complete execution, end to end, with a **stubbed tool**
``persist``       checkpoint + read back through the signed store

The fifth deserves care, for the same reason `benchmark_workflows.py` says of
its own engine figure. `pipeline` is **kernel overhead** — context, intent,
planning, resolution, the gate, the state machine, observation, verification,
the result and the telemetry write — with the Windows call at the bottom
replaced by a no-op. It is not how long "open Chrome" takes: opening Chrome is
dominated by Chrome. Reporting the two as one number would flatter the kernel by
hiding it inside the application's latency.

Per-stage latency is read from the kernel's own metrics rather than re-timed
here, so what this prints is the same measurement the `/api/kernel/metrics`
endpoint serves.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

# Repointed before anything imports a store, so this script cannot write into
# the real history. `settings.data_dir` reads this module global at call time,
# so assigning the field would not move it.
import app.config as config_module  # noqa: E402

config_module.DATA_DIR = Path(tempfile.mkdtemp(prefix="nexus-kernel-bench-")) / "data"

import automation  # noqa: E402,F401  registers every tool

from automation.registry import ToolResult, registry as tool_registry  # noqa: E402
from kernel.capabilities import resolve  # noqa: E402
from kernel.core import kernel  # noqa: E402
from kernel.models import (  # noqa: E402
    ExecutionKind,
    KernelExecutionContext,
    KernelPlanStep,
    KernelState,
)
from kernel.policy import gate, preflight  # noqa: E402
from kernel.store import store  # noqa: E402
from kernel.telemetry import metrics  # noqa: E402


@dataclass
class Measurement:
    key: str
    description: str
    samples: list[float] = field(default_factory=list)
    unavailable: str = ""

    @property
    def median_ms(self) -> float | None:
        return round(statistics.median(self.samples), 3) if self.samples else None

    @property
    def p95_ms(self) -> float | None:
        if len(self.samples) < 2:
            return self.median_ms
        ordered = sorted(self.samples)
        return round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "description": self.description,
            "runs": len(self.samples),
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
            "min_ms": round(min(self.samples), 3) if self.samples else None,
            "max_ms": round(max(self.samples), 3) if self.samples else None,
            "unavailable": self.unavailable,
        }


def time_sync(fn: Callable[[], Any], repeat: int) -> list[float]:
    samples: list[float] = []
    for _ in range(repeat):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000)
    return samples


async def time_async(fn: Callable[[], Awaitable[Any]], repeat: int) -> list[float]:
    samples: list[float] = []
    for _ in range(repeat):
        started = time.perf_counter()
        await fn()
        samples.append((time.perf_counter() - started) * 1000)
    return samples


def stub_every_tool() -> None:
    """Replace each tool's executor with a no-op, so what is left is overhead."""

    def make(name: str):
        async def run(_model: Any) -> ToolResult:
            return ToolResult.ok(f"{name} completed (stubbed)")

        return run

    for spec in tool_registry.all():
        tool_registry._tools[spec.name] = dataclasses.replace(spec, executor=make(spec.name))


def approve_everything() -> None:
    from security.permissions import permission_broker

    async def request(**_kwargs: Any) -> bool:
        return True

    permission_broker.request = request  # type: ignore[method-assign]


def resources() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        import os

        import psutil

        process = psutil.Process(os.getpid())
        process.cpu_percent(interval=None)
        time.sleep(0.2)
        out["process_cpu_percent"] = round(process.cpu_percent(interval=None), 1)
        out["process_rss_mb"] = round(process.memory_info().rss / (1024 * 1024), 1)
        out["system_cpu_percent"] = round(psutil.cpu_percent(interval=0.2), 1)
        out["system_ram_percent"] = round(psutil.virtual_memory().percent, 1)
    except Exception as exc:  # noqa: BLE001
        out["cpu_ram"] = f"unavailable: {exc}"

    # The kernel runs no local inference — planning is a network call to
    # NVIDIA's hosted endpoint — so there is no local GPU work to attribute.
    out["gpu_note"] = "the kernel runs no local inference; nothing here is GPU-bound"
    return out


async def main() -> int:
    parser = argparse.ArgumentParser(description="Nexus kernel benchmark")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    stub_every_tool()
    approve_everything()

    step = KernelPlanStep(
        id="step_1", capability="open_application", parameters={"name": "chrome"}
    )
    plan = [
        KernelPlanStep(id="step_1", capability="open_application", parameters={"name": "chrome"}),
        KernelPlanStep(id="step_2", capability="wait_for_window",
                       parameters={"title_contains": "chrome"}),
        KernelPlanStep(id="step_3", capability="take_screenshot"),
    ]

    before = resources()
    measurements: list[Measurement] = []

    measurements.append(
        Measurement(
            "resolve", "one capability resolved against the registries",
            time_sync(lambda: resolve(step), args.repeat),
        )
    )

    resolution = resolve(step)
    measurements.append(
        Measurement(
            "gate", "one step through the policy gate",
            time_sync(lambda: gate(step, resolution, execution_id="bench"), args.repeat),
        )
    )

    resolutions = [resolve(s) for s in plan]
    measurements.append(
        Measurement(
            "preflight", "a three-step plan gated before anything runs",
            time_sync(
                lambda: preflight(plan, resolutions, execution_id="bench"), args.repeat
            ),
        )
    )

    def one_transition() -> None:
        context = KernelExecutionContext(request="bench")
        context.transition(KernelState.CONTEXT_BUILDING)

    measurements.append(
        Measurement(
            "transition", "one recorded state-machine transition",
            time_sync(one_transition, args.repeat * 4),
        )
    )

    def one_persist() -> None:
        context = KernelExecutionContext(request="bench")
        store.save(context)
        store.load(context.execution_id)

    measurements.append(
        Measurement(
            "persist", "checkpoint + read back through the signed store",
            time_sync(one_persist, args.repeat),
        )
    )

    metrics.clear()

    async def one_pipeline() -> None:
        await kernel.execute(
            "", kind=ExecutionKind.DESKTOP, tool="open_application",
            parameters={"name": "chrome"}, source="api",
        )

    measurements.append(
        Measurement(
            "pipeline", "a complete execution with a stubbed tool (kernel overhead)",
            await time_async(one_pipeline, args.repeat),
        )
    )

    after = resources()
    stages = metrics.snapshot()

    print(f"\nNexus kernel benchmark — {args.repeat} runs each\n")
    print(f"{'measure':<12} {'runs':>5} {'median':>10} {'p95':>10}   description")
    print("-" * 100)
    for m in measurements:
        median = f"{m.median_ms:.3f}ms" if m.median_ms is not None else "n/a"
        p95 = f"{m.p95_ms:.3f}ms" if m.p95_ms is not None else "n/a"
        print(f"{m.key:<12} {len(m.samples):>5} {median:>10} {p95:>10}   {m.description}")

    print("\nPer-stage latency, as the kernel itself measured it")
    if stages["latency"]:
        for stage, values in stages["latency"].items():
            print(
                f"  {stage:<14} p50 {values['p50_ms']:>5}ms  p95 {values['p95_ms']:>5}ms  "
                f"({values['samples']} samples)"
            )
    else:
        print("  unavailable: no execution recorded a stage timing")

    print("\nOutcome rates")
    for key, value in stages["rates"].items():
        print(f"  {key:<16} {value}")

    print("\nResources (after)")
    for key, value in after.items():
        print(f"  {key}: {value}")

    report = {
        "measurements": [m.to_dict() for m in measurements],
        "stages": stages,
        "resources_before": before,
        "resources_after": after,
        "note": (
            "`pipeline` uses a stubbed tool and is kernel overhead, not step latency. "
            "Nothing here is estimated."
        ),
    }

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
