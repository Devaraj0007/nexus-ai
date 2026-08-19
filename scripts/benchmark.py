"""Nexus benchmark suite (phase 10.5 – 10.7).

Runs real tasks against the real machine and reports what actually happened.
There are no synthetic numbers here and no target figures baked in: the phase
is explicit that performance claims must be measured, so this prints what it
measured and nothing else.

    .venv\\Scripts\\python.exe scripts\\benchmark.py
    .venv\\Scripts\\python.exe scripts\\benchmark.py --safe      # skip anything visible
    .venv\\Scripts\\python.exe scripts\\benchmark.py --repeat 3
    .venv\\Scripts\\python.exe scripts\\benchmark.py --json report.json

Benchmarks are tagged by what they disturb:

``quiet``
    Observation and system queries. Nothing moves on screen.
``visible``
    Opens or focuses an application. Skipped by ``--safe``.
``network``
    Needs the browser and the internet. Skipped by ``--safe``.

Latency is wall clock from submission to a terminal task state, which is what
the user experiences — not the sum of the parts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


@dataclass
class Benchmark:
    key: str
    request: str
    tag: str  # quiet | visible | network
    description: str


BENCHMARKS: list[Benchmark] = [
    Benchmark("A", "take a screenshot", "quiet", "Screen capture, fast path"),
    Benchmark("B", "show me cpu and memory", "quiet", "System query, fast path"),
    Benchmark("C", "what applications are running", "quiet", "Window enumeration"),
    Benchmark("D", "what is on my screen", "quiet", "Screen observation"),
    Benchmark("E", "open notepad", "visible", "Application launch and verify"),
    Benchmark("F", "create a folder called NexusBenchmark on my desktop", "visible", "Filesystem write"),
    Benchmark("G", "search google for python interview questions", "network", "Browser search"),
]


@dataclass
class Run:
    ok: bool
    latency_ms: int
    steps: int
    recoveries: int
    ai_calls: int
    error: str = ""
    complexity: str = ""


@dataclass
class Result:
    benchmark: Benchmark
    runs: list[Run] = field(default_factory=list)
    skipped: str = ""

    @property
    def attempted(self) -> int:
        return len(self.runs)

    @property
    def successes(self) -> int:
        return sum(1 for r in self.runs if r.ok)

    @property
    def success_rate(self) -> float:
        return round(self.successes / self.attempted, 3) if self.attempted else 0.0

    @property
    def median_ms(self) -> int:
        return int(statistics.median([r.latency_ms for r in self.runs])) if self.runs else 0

    @property
    def recoveries(self) -> int:
        return sum(r.recoveries for r in self.runs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.benchmark.key,
            "request": self.benchmark.request,
            "tag": self.benchmark.tag,
            "skipped": self.skipped,
            "attempted": self.attempted,
            "successes": self.successes,
            "success_rate": self.success_rate,
            "median_latency_ms": self.median_ms,
            "recoveries": self.recoveries,
            "runs": [
                {
                    "ok": r.ok,
                    "latency_ms": r.latency_ms,
                    "steps": r.steps,
                    "recoveries": r.recoveries,
                    "ai_calls": r.ai_calls,
                    "complexity": r.complexity,
                    "error": r.error,
                }
                for r in self.runs
            ],
        }


def _ai_call_total() -> int:
    """Count AI requests seen so far in the audit ring buffer.

    Counted globally rather than per task because `nvidia_client` records
    AI_REQUEST without a task_id — filtering by task returns zero for every
    task, which would report "0 AI calls" for a run that made several. The
    benchmark runs tasks strictly sequentially, so the delta across one run is
    that run's calls.
    """
    from security.audit import audit

    return sum(1 for e in audit.tail(limit=2000) if e.get("event") == "AI_REQUEST")


async def run_one(benchmark: Benchmark) -> Run:
    from agent.graph import runtime

    ai_before = _ai_call_total()
    started = time.perf_counter()
    try:
        record = await runtime.run_sync(benchmark.request)
    except Exception as exc:  # noqa: BLE001 - a crash is a result, not an abort
        return Run(
            ok=False,
            latency_ms=int((time.perf_counter() - started) * 1000),
            steps=0,
            recoveries=0,
            ai_calls=max(0, _ai_call_total() - ai_before),
            error=f"{type(exc).__name__}: {exc}"[:200],
        )

    latency = int((time.perf_counter() - started) * 1000)
    return Run(
        ok=record.status.value == "completed",
        latency_ms=latency,
        steps=len(record.steps),
        recoveries=record.recovery_attempts,
        ai_calls=max(0, _ai_call_total() - ai_before),
        error=record.error[:200],
        complexity=str((record.budget or {}).get("complexity", "")),
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description="Nexus benchmark suite")
    parser.add_argument("--safe", action="store_true", help="quiet benchmarks only")
    parser.add_argument("--repeat", type=int, default=1, help="runs per benchmark")
    parser.add_argument("--json", default="", help="also write the report to this path")
    parser.add_argument("--only", default="", help="comma-separated benchmark keys")
    args = parser.parse_args()

    import automation  # noqa: F401  registers tools
    from app.config import settings

    wanted = {s.strip().upper() for s in args.only.split(",") if s.strip()} or None

    print()
    print("NEXUS BENCHMARK")
    print("=" * 78)
    print(f"  mode={settings.automation_mode.value}  model={settings.nvidia_model}")
    print(f"  ai_configured={settings.ai_configured}  repeat={args.repeat}  safe={args.safe}")
    print("=" * 78)

    results: list[Result] = []
    for benchmark in BENCHMARKS:
        if wanted and benchmark.key not in wanted:
            continue

        result = Result(benchmark=benchmark)
        if args.safe and benchmark.tag != "quiet":
            result.skipped = f"--safe skips {benchmark.tag} benchmarks"
            results.append(result)
            print(f"  {benchmark.key}  SKIP  {benchmark.request}")
            continue

        for _ in range(max(1, args.repeat)):
            result.runs.append(await run_one(benchmark))
            await asyncio.sleep(0.4)  # let the desktop settle between runs

        results.append(result)
        verdict = "ok  " if result.success_rate == 1.0 else "FAIL"
        print(
            f"  {benchmark.key}  {verdict}  {result.benchmark.request[:42]:<42} "
            f"{result.median_ms:>6} ms  {result.successes}/{result.attempted}"
        )
        for run in result.runs:
            if run.error:
                print(f"          error: {run.error[:100]}")

    attempted = [r for r in results if r.attempted]
    total_runs = sum(r.attempted for r in attempted)
    total_ok = sum(r.successes for r in attempted)
    latencies = [run.latency_ms for r in attempted for run in r.runs]

    print("=" * 78)
    print("  MEASURED RESULTS")
    print(f"    Benchmarks run:        {len(attempted)} of {len(results)}")
    print(f"    Task success rate:     {total_ok}/{total_runs}"
          + (f"  ({round(100 * total_ok / total_runs)}%)" if total_runs else ""))
    if latencies:
        print(f"    Median task latency:   {int(statistics.median(latencies))} ms")
        print(f"    Slowest task:          {max(latencies)} ms")
        print(f"    Fastest task:          {min(latencies)} ms")
    print(f"    Recovery attempts:     {sum(r.recoveries for r in attempted)}")
    print(f"    AI calls:              {sum(run.ai_calls for r in attempted for run in r.runs)}")
    print("=" * 78)
    print()

    # Close the browser explicitly. Left to interpreter exit, Playwright's
    # subprocess transport is finalised after the event loop has gone and
    # Windows prints an "I/O operation on closed pipe" traceback over the
    # results — noise that looks like a failure and is not.
    try:
        from automation.browser import session as browser_session

        await browser_session.stop()
    except Exception as exc:  # noqa: BLE001 - cleanup must not fail the report
        print(f"  (browser cleanup: {exc})")

    payload = {
        "mode": settings.automation_mode.value,
        "model": settings.nvidia_model,
        "ai_configured": settings.ai_configured,
        "repeat": args.repeat,
        "safe": args.safe,
        "results": [r.to_dict() for r in results],
        "totals": {
            "runs": total_runs,
            "successes": total_ok,
            "median_latency_ms": int(statistics.median(latencies)) if latencies else 0,
        },
    }
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  report written to {args.json}\n")

    return 0 if total_runs and total_ok == total_runs else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
