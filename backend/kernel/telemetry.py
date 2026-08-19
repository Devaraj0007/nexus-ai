"""Kernel observability (section 21).

Per-stage latency and six rates, held in memory and exposed over the API. One
row per execution is also written to `intelligence.telemetry`, the Phase 11
learning dataset, so kernel executions land in the same dataset ordinary tasks
do rather than in a parallel one.

The constraint that module states applies here unchanged and is worth repeating
because this is the layer most tempted to break it: **no secrets, and no
invented fields**. What is recorded is capability *names*, provider names,
durations, verdicts and counts. Never parameters -- that is where a path, a
password or a pasted token would be. A stage that did not run is absent from the
percentiles rather than counted as zero, because a planning stage that was
skipped by the fast path is not "planning that took no time".
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from kernel.models import (
    ExecutionStatus,
    KernelExecutionContext,
    KernelResult,
    VerificationState,
)

log = logging.getLogger("nexus.kernel.telemetry")

#: Samples kept per stage. Enough for a stable p95, small enough to be free.
WINDOW = 200

_STAGES = (
    "context", "intent", "planning", "capability", "policy", "permission",
    "execution", "observation", "verification", "recovery", "total",
)


def _percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


class KernelMetrics:
    """In-memory latency and outcome counters. Reset on restart, by design --
    the durable record is the execution history on disk."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latency: dict[str, list[int]] = {stage: [] for stage in _STAGES}
        self._counts: dict[str, int] = {}

    # -- recording -----------------------------------------------------
    def _bump(self, key: str, amount: int = 1) -> None:
        self._counts[key] = self._counts.get(key, 0) + amount

    def record(self, context: KernelExecutionContext, result: KernelResult) -> None:
        timings = context.timings.to_dict()
        with self._lock:
            for stage in _STAGES:
                value = int(timings.get(f"{stage}_ms", 0) or 0)
                if value <= 0:
                    continue
                samples = self._latency[stage]
                samples.append(value)
                if len(samples) > WINDOW:
                    del samples[: len(samples) - WINDOW]

            self._bump("executions")
            self._bump(f"status.{result.status.value}")
            self._bump(f"kind.{result.kind.value}")
            self._bump(f"verification.{result.verification.value}")
            if context.recoveries:
                self._bump("recovered", 1)
            if context.retries:
                self._bump("retries", context.retries)
            self._bump("tool_calls", context.tool_calls)

        self._write_learning_row(context, result)

    def _write_learning_row(
        self, context: KernelExecutionContext, result: KernelResult
    ) -> None:
        """One row in the Phase 11 dataset. Never fails an execution."""
        try:
            from intelligence.profiles import profiles, strategy_id
            from intelligence.telemetry import StageTiming, TaskOutcome, learning_log

            application = ""
            for step in context.plan.steps:
                if step.target:
                    application = step.target
                    break
            profile = profiles.get(application or "unknown")
            method = profile.preferred_method.value if profile.preferred_method else "unknown"

            timings = context.timings
            learning_log.record(
                TaskOutcome(
                    task_id=result.execution_id,
                    goal=result.goal,
                    application=application if profiles.known(application) else "",
                    strategy=strategy_id(
                        application or "kernel", method, result.kind.value
                    ),
                    complexity=f"kernel:{result.kind.value}",
                    tools=result.tools[:40],
                    observation_sources=[s.value for s in profile.observation_sources[:2]],
                    step_count=len(result.steps),
                    completed_count=sum(
                        1 for s in result.steps if s.status == "SUCCESS"
                    ),
                    failed_count=sum(1 for s in result.steps if s.status == "FAILED"),
                    recovery_attempts=context.recoveries,
                    success=result.status is ExecutionStatus.SUCCESS,
                    # Recorded, not inferred: the kernel knows which of the
                    # taxonomy's failures this was, and a label guessed later
                    # from timings would be worse than no label at all.
                    failure_mode=_failure_mode(result),
                    error_code=result.error_code.value if result.error_code else "",
                    verification={
                        VerificationState.PASS: "pass",
                        VerificationState.FAIL: "fail",
                        VerificationState.UNKNOWN: "uncertain",
                        VerificationState.TIMEOUT: "unknown",
                    }[result.verification],
                    # Nothing in the kernel measures a confidence, so it stays
                    # null rather than being defaulted into the training set.
                    confidence=None,
                    timings=StageTiming(
                        intent_ms=timings.intent_ms,
                        context_ms=timings.context_ms,
                        observation_ms=timings.observation_ms,
                        planning_ms=timings.planning_ms,
                        execution_ms=timings.execution_ms,
                        verification_ms=timings.verification_ms,
                        total_ms=timings.total_ms,
                    ),
                    environment={
                        "engine": "kernel",
                        "device": result.device,
                        "source": context.source,
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001 - telemetry must never fail a run
            log.debug("could not record kernel telemetry: %s", exc)

    # -- reporting -----------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            latency = {
                stage: {
                    "samples": len(values),
                    "p50_ms": _percentile(values, 0.5),
                    "p95_ms": _percentile(values, 0.95),
                    "max_ms": max(values) if values else 0,
                }
                for stage, values in self._latency.items()
                if values
            }
            counts = dict(self._counts)

        total = counts.get("executions", 0)

        def rate(key: str) -> float:
            return round(counts.get(key, 0) / total, 4) if total else 0.0

        return {
            "executions": total,
            "latency": latency,
            "counts": counts,
            "rates": {
                "success": rate(f"status.{ExecutionStatus.SUCCESS.value}"),
                "partial_success": rate(f"status.{ExecutionStatus.PARTIAL_SUCCESS.value}"),
                "failure": rate(f"status.{ExecutionStatus.FAILED.value}"),
                "blocked": rate(f"status.{ExecutionStatus.BLOCKED.value}"),
                "cancellation": rate(f"status.{ExecutionStatus.CANCELLED.value}"),
                "timeout": rate(f"status.{ExecutionStatus.TIMEOUT.value}"),
                "verification": rate(f"verification.{VerificationState.PASS.value}"),
                "recovery": rate("recovered"),
            },
        }

    def clear(self) -> None:
        with self._lock:
            self._latency = {stage: [] for stage in _STAGES}
            self._counts = {}


def _failure_mode(result: KernelResult) -> str:
    """The phase 17 failure label for a finished execution.

    Empty for a success. A cancellation and a refusal are recorded as what they
    are -- decisions -- and `learning.labels` keeps them out of the failure
    model's training set for exactly that reason.
    """
    from learning.labels import FailureMode, from_error_code

    if result.status is ExecutionStatus.SUCCESS:
        return ""
    if result.status is ExecutionStatus.CANCELLED:
        return FailureMode.CANCELLED.value
    if result.status is ExecutionStatus.TIMEOUT:
        return FailureMode.TIMEOUT.value

    mode = from_error_code(result.error_code.value if result.error_code else "")
    if mode is FailureMode.UNKNOWN and result.verification is VerificationState.FAIL:
        return FailureMode.VERIFICATION_FAILURE.value
    return mode.value


metrics = KernelMetrics()
