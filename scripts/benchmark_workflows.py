"""Workflow performance benchmark (phase 12, step 47).

Measures the workflow layer and prints what it measured. There are no target
figures baked in and nothing is estimated: the spec's instruction is explicit —
*do not invent benchmark numbers* — so a measurement that could not be taken is
reported as unavailable rather than filled in.

    .venv\\Scripts\\python.exe scripts\\benchmark_workflows.py
    .venv\\Scripts\\python.exe scripts\\benchmark_workflows.py --repeat 20
    .venv\\Scripts\\python.exe scripts\\benchmark_workflows.py --json report.json
    .venv\\Scripts\\python.exe scripts\\benchmark_workflows.py --real   # touches the desktop

What is measured, and what each number means:

``design``        natural language -> a validated definition, deterministic path
``validate``      structural and safety validation of a definition
``dry_run``       the full dry-run report, including dependency waves
``persist``       save + load a definition through the signed store
``trigger``       matching one event against a registered trigger
``schedule``      computing the next occurrence of a schedule
``engine``        one step through the engine with a **null executor**

The last one deserves care. It is *engine overhead* — condition evaluation,
checkpointing, event emission, state transitions — with the real tool call
replaced by a no-op. It is not how long a step takes: opening Chrome is
dominated by Chrome. Reporting the two as one number would flatter the engine by
hiding it inside the application's own latency, so they are kept separate, and
`--real` measures the honest end-to-end figure against the actual desktop.

Resource usage is sampled with `psutil` around the run. GPU and VRAM are
reported only if a source for them exists; nothing here estimates them.
"""

from __future__ import annotations

import argparse
import asyncio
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

# The data directory is repointed *before* anything imports a store, so this
# script cannot write into the user's real workflow history. `settings.data_dir`
# reads this module global at call time, so assigning the field would not move it.
import app.config as config_module  # noqa: E402

config_module.DATA_DIR = Path(tempfile.mkdtemp(prefix="nexus-bench-")) / "data"

import automation  # noqa: E402,F401  registers every tool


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


async def time_it(fn: Callable[[], Awaitable[Any]], repeat: int) -> list[float]:
    samples: list[float] = []
    for _ in range(repeat):
        started = time.perf_counter()
        await fn()
        samples.append((time.perf_counter() - started) * 1000)
    return samples


def resources() -> dict[str, Any]:
    """CPU, RAM, and GPU only if something can actually report it."""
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

    # No GPU work happens in the workflow layer — planning is a network call to
    # NVIDIA's hosted endpoint, not local inference — so there is nothing local
    # to attribute VRAM to. Reported as such rather than as a zero.
    try:
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            used, total = "", ""
            parts = [p.strip() for p in result.stdout.strip().splitlines()[0].split(",")]
            if len(parts) == 3:
                out["gpu_utilisation_percent"] = float(parts[0])
                used, total = parts[1], parts[2]
                out["vram_used_mb"] = float(used)
                out["vram_total_mb"] = float(total)
            out["gpu_note"] = (
                "whole-machine figures; the workflow layer runs no local inference, "
                "so none of this is attributable to it"
            )
        else:
            out["gpu"] = "unavailable: nvidia-smi returned no data"
    except Exception as exc:  # noqa: BLE001
        out["gpu"] = f"unavailable: {exc}"

    return out


async def measure_all(repeat: int) -> list[Measurement]:
    from workflows import templates as template_catalogue
    from workflows.engine import WorkflowEngine
    from workflows.models import Trigger, TriggerType, WorkflowExecution
    from workflows.planner import planner
    from workflows.scheduler import next_occurrence
    from workflows.store import WorkflowStore
    from workflows.triggers import TriggerEvent, matches
    from workflows.validator import validate

    from datetime import datetime

    measurements: list[Measurement] = []
    sample = template_catalogue.TEMPLATES["daily_workspace"].instantiate()

    # -- design ---------------------------------------------------------
    m = Measurement("design", "natural language -> validated definition (deterministic)")
    m.samples = await time_it(
        lambda: planner.from_text(
            "Every weekday morning open Chrome, VS Code and Slack", allow_ai=False
        ),
        repeat,
    )
    measurements.append(m)

    # -- validate -------------------------------------------------------
    m = Measurement("validate", "structural and safety validation")
    m.samples = await time_it(lambda: _sync(lambda: validate(sample)), repeat)
    measurements.append(m)

    # -- dry run --------------------------------------------------------
    engine = WorkflowEngine()
    m = Measurement("dry_run", "full dry-run report including dependency waves")
    m.samples = await time_it(lambda: engine.dry_run(sample), repeat)
    measurements.append(m)

    # -- persistence ----------------------------------------------------
    store = WorkflowStore()
    m = Measurement("persist", "save + load through the integrity-stamped store")

    async def round_trip() -> None:
        store.save(sample)
        store.load(sample.workflow_id)

    m.samples = await time_it(round_trip, repeat)
    measurements.append(m)

    # -- trigger matching -----------------------------------------------
    trigger = Trigger(type=TriggerType.FILE_EVENT, extensions=["csv"])
    event = TriggerEvent(type=TriggerType.FILE_EVENT, subject="x.csv", extension="csv")
    m = Measurement("trigger", "matching one event against a registered trigger")
    m.samples = await time_it(lambda: _sync(lambda: matches(trigger, event)), repeat)
    measurements.append(m)

    # -- schedule -------------------------------------------------------
    schedule = Trigger(type=TriggerType.SCHEDULE, schedule_kind=None, at="09:00")
    from workflows.models import ScheduleKind

    schedule.schedule_kind = ScheduleKind.WEEKDAYS
    now = datetime.now().astimezone()
    m = Measurement("schedule", "computing the next occurrence")
    m.samples = await time_it(lambda: _sync(lambda: next_occurrence(schedule, after=now)), repeat)
    measurements.append(m)

    # -- engine overhead -------------------------------------------------
    # The tool call is replaced with a no-op so what is left is the engine:
    # conditions, checkpointing, events, transitions.
    from agent import executor as executor_module

    class NullOutcome:
        success = True
        error = ""
        policy_blocked = False
        permission_denied = False
        hijacked = False
        result = {"message": "", "data": {}, "evidence": None}
        verification = None
        observation = None

    original = executor_module.executor.run

    async def null_run(plan_step, task_id=""):  # noqa: ANN001
        return NullOutcome()

    executor_module.executor.run = null_run  # type: ignore[assignment]
    try:
        m = Measurement(
            "engine",
            "one 5-step run with a null executor (engine overhead only, not real step time)",
        )

        async def one_run() -> None:
            execution, error = engine.start(sample)
            if error:
                return
            await engine.run(sample, execution)

        # `daily_workspace` needs desktop.control; grant it so the run proceeds.
        sample.approved_permissions = list(sample.required_permissions)
        m.samples = await time_it(one_run, repeat)
        if m.samples:
            per_step = [s / max(1, len(sample.steps)) for s in m.samples]
            # Plain hyphen: this goes to a Windows console that is not
            # reliably UTF-8, and an em dash arrives there as mojibake.
            m.description += f" - {round(statistics.median(per_step), 3)}ms per step"
        measurements.append(m)
    finally:
        executor_module.executor.run = original  # type: ignore[assignment]

    return measurements


async def _sync(fn: Callable[[], Any]) -> Any:
    return fn()


async def measure_concurrent(repeat: int) -> dict[str, Any]:
    """Single vs. several workflows, so the comparison the spec asks for is real."""
    from agent import executor as executor_module
    from workflows import templates as template_catalogue
    from workflows.engine import WorkflowEngine

    class NullOutcome:
        success = True
        error = ""
        policy_blocked = False
        permission_denied = False
        hijacked = False
        result = {"message": "", "data": {}, "evidence": None}
        verification = None
        observation = None

    original = executor_module.executor.run

    async def null_run(plan_step, task_id=""):  # noqa: ANN001
        return NullOutcome()

    executor_module.executor.run = null_run  # type: ignore[assignment]
    engine = WorkflowEngine()

    def fresh():
        workflow = template_catalogue.TEMPLATES["daily_workspace"].instantiate()
        workflow.approved_permissions = list(workflow.required_permissions)
        return workflow

    async def run_n(n: int) -> float:
        flows = [fresh() for _ in range(n)]
        started = time.perf_counter()
        await asyncio.gather(
            *(engine.run(w, engine.start(w)[0]) for w in flows)
        )
        return (time.perf_counter() - started) * 1000

    try:
        single = [await run_n(1) for _ in range(repeat)]
        triple = [await run_n(3) for _ in range(repeat)]
    finally:
        executor_module.executor.run = original  # type: ignore[assignment]

    return {
        "one_workflow_median_ms": round(statistics.median(single), 3),
        "three_workflows_median_ms": round(statistics.median(triple), 3),
        "note": (
            "engine overhead only (null executor). Three concurrent workflows are "
            "measured here purely as engine cost; in the real system the conflict "
            "detector would queue any two that both drive the desktop."
        ),
    }


async def measure_real() -> dict[str, Any]:
    """One real workflow against the real desktop (--real)."""
    from workflows.engine import WorkflowEngine
    from workflows.models import (
        RetryPolicy, Verification, Workflow, WorkflowStep,
    )
    from workflows.toolmap import apply_contract

    step = apply_contract(
        WorkflowStep(
            step_id="observe",
            action="observe_screen",
            parameters={"include_ocr": False},
            description="Observe the real desktop",
            timeout=30.0,
            retry=RetryPolicy(max_attempts=1),
        )
    )
    capture = apply_contract(
        WorkflowStep(
            step_id="capture",
            action="take_screenshot",
            parameters={},
            description="Capture the real screen",
            depends_on=["observe"],
            timeout=30.0,
        )
    )
    workflow = Workflow(name="Benchmark (real)", steps=[step, capture])
    workflow.approved_permissions = list(workflow.required_permissions)

    engine = WorkflowEngine()
    started = time.perf_counter()
    execution, error = engine.start(workflow)
    if error:
        return {"ran": False, "error": error}
    await engine.run(workflow, execution)
    elapsed = (time.perf_counter() - started) * 1000

    return {
        "ran": True,
        "state": execution.state.value,
        "total_ms": round(elapsed, 1),
        "steps": [
            {
                "step_id": r.step_id,
                "success": r.success,
                "duration_ms": r.duration_ms,
                "verification": r.verification,
                "error": r.error,
            }
            for r in execution.completed_steps
        ],
        "error": execution.error,
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description="Nexus workflow benchmark")
    parser.add_argument("--repeat", type=int, default=10, help="samples per measurement")
    parser.add_argument("--json", default="", help="also write the report here")
    parser.add_argument(
        "--real", action="store_true", help="also run one real workflow against the desktop"
    )
    args = parser.parse_args()

    print("Nexus workflow benchmark")
    print(f"data dir: {config_module.DATA_DIR}  (temporary; your real data is untouched)")
    print(f"samples per measurement: {args.repeat}\n")

    before = resources()
    measurements = await measure_all(args.repeat)
    concurrency = await measure_concurrent(max(3, args.repeat // 3))
    after = resources()

    print(f"{'measurement':<12} {'runs':>5} {'median':>10} {'p95':>10}   description")
    print("-" * 100)
    for m in measurements:
        median = f"{m.median_ms:.3f}ms" if m.median_ms is not None else "n/a"
        p95 = f"{m.p95_ms:.3f}ms" if m.p95_ms is not None else "n/a"
        print(f"{m.key:<12} {len(m.samples):>5} {median:>10} {p95:>10}   {m.description}")

    print("\nConcurrency")
    print(f"  1 workflow  : {concurrency['one_workflow_median_ms']}ms")
    print(f"  3 workflows : {concurrency['three_workflows_median_ms']}ms")
    print(f"  {concurrency['note']}")

    print("\nResources (after)")
    for key, value in after.items():
        print(f"  {key}: {value}")

    real: dict[str, Any] = {}
    if args.real:
        print("\nReal workflow against the real desktop")
        real = await measure_real()
        if real.get("ran"):
            print(f"  state: {real['state']}  total: {real['total_ms']}ms")
            for entry in real["steps"]:
                print(
                    f"    {entry['step_id']:<10} {entry['duration_ms']:>6}ms  "
                    f"success={entry['success']}  verification={entry['verification']}"
                )
        else:
            print(f"  did not run: {real.get('error')}")

    report = {
        "measurements": [m.to_dict() for m in measurements],
        "concurrency": concurrency,
        "resources_before": before,
        "resources_after": after,
        "real_run": real,
        "note": (
            "Engine figures use a null executor and are engine overhead, not step "
            "latency. Nothing here is estimated."
        ),
    }

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
