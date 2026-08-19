"""Distributed observability (phase 14, steps 36, 41, 42.2).

Latency and availability, and nothing else. The spec's list of what must never
be logged — credentials, keys, tokens, private task content — is enforced here
by *shape* rather than by care: a `TaskTiming` has no field that can hold a
parameter, an output or a message body, so there is nowhere for one to be put.
The task id, the device ids, the action name and six integers are the whole
record.

Latency is split into four spans because "the remote task took 4 seconds" does
not tell you whether to fix the network or the target machine:

``dispatch_ms``    controller-side validation, authorisation and signing
``network_ms``     round trip minus what the device says it spent executing
``execution_ms``   the device's own measurement of the work
``verification_ms``the device's proof, measured inside `execution_ms`

`network_ms` is derived by subtraction and is therefore approximate — it
includes the target's own message handling, and it cannot be negative, so a
device that over-reports its execution time shows as zero rather than as a
nonsense figure. That is stated because a metric that quietly lies is worse
than one that admits its resolution.

Nothing here ranks devices or predicts anything. Collecting outcomes for a
future learning layer is explicitly Phase 14's job (step 41, pillar 2);
*learning from them* is explicitly not.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("nexus.distributed.observability")

MAX_SAMPLES = 1000


@dataclass
class TaskTiming:
    """One remote task's latency profile. No payload fields exist here."""

    task_id: str
    target_device: str
    source_device: str = ""
    action: str = ""
    kind: str = "tool"
    dispatch_ms: int = 0
    round_trip_ms: int = 0
    execution_ms: int = 0
    verification_ms: int = 0
    total_ms: int = 0
    success: bool = False
    error_code: str = ""
    verification: str = "UNKNOWN"

    @property
    def network_ms(self) -> int:
        return max(0, self.round_trip_ms - self.execution_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "target_device": self.target_device,
            "source_device": self.source_device,
            "action": self.action,
            "kind": self.kind,
            "dispatch_ms": self.dispatch_ms,
            "network_ms": self.network_ms,
            "round_trip_ms": self.round_trip_ms,
            "execution_ms": self.execution_ms,
            "verification_ms": self.verification_ms,
            "total_ms": self.total_ms,
            "success": self.success,
            "error_code": self.error_code,
            "verification": self.verification,
        }


@dataclass
class DeviceMetrics:
    """Rolling counters for one device."""

    device_id: str
    dispatched: int = 0
    completed: int = 0
    failed: int = 0
    rejected: int = 0
    cancelled: int = 0
    timed_out: int = 0
    #: Heartbeat windows observed, and how many of them the device answered.
    heartbeat_windows: int = 0
    heartbeats_seen: int = 0
    latencies: deque[int] = field(default_factory=lambda: deque(maxlen=200))

    @property
    def failure_rate(self) -> float:
        settled = self.completed + self.failed + self.timed_out
        return round((self.failed + self.timed_out) / settled, 4) if settled else 0.0

    @property
    def availability(self) -> float:
        if not self.heartbeat_windows:
            return 0.0
        return round(self.heartbeats_seen / self.heartbeat_windows, 4)

    @property
    def median_latency_ms(self) -> int:
        if not self.latencies:
            return 0
        ordered = sorted(self.latencies)
        return ordered[len(ordered) // 2]

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "dispatched": self.dispatched,
            "completed": self.completed,
            "failed": self.failed,
            "rejected": self.rejected,
            "cancelled": self.cancelled,
            "timed_out": self.timed_out,
            "failure_rate": self.failure_rate,
            "availability": self.availability,
            "median_latency_ms": self.median_latency_ms,
            "samples": len(self.latencies),
        }


class DistributedMetrics:
    """In-process counters plus a bounded sample of recent timings."""

    def __init__(self) -> None:
        self._devices: dict[str, DeviceMetrics] = {}
        self._samples: deque[TaskTiming] = deque(maxlen=MAX_SAMPLES)
        self._lock = threading.Lock()

    def _for(self, device_id: str) -> DeviceMetrics:
        metrics = self._devices.get(device_id)
        if metrics is None:
            metrics = DeviceMetrics(device_id=device_id)
            self._devices[device_id] = metrics
        return metrics

    def dispatched(self, device_id: str) -> None:
        with self._lock:
            self._for(device_id).dispatched += 1

    def rejected(self, device_id: str) -> None:
        with self._lock:
            self._for(device_id).rejected += 1

    def cancelled(self, device_id: str) -> None:
        with self._lock:
            self._for(device_id).cancelled += 1

    def heartbeat_window(self, device_id: str, *, answered: bool) -> None:
        with self._lock:
            metrics = self._for(device_id)
            metrics.heartbeat_windows += 1
            if answered:
                metrics.heartbeats_seen += 1

    def record(self, timing: TaskTiming) -> None:
        with self._lock:
            self._samples.append(timing)
            metrics = self._for(timing.target_device)
            if timing.success:
                metrics.completed += 1
            elif timing.error_code == "TIMEOUT":
                metrics.timed_out += 1
            else:
                metrics.failed += 1
            if timing.total_ms:
                metrics.latencies.append(timing.total_ms)

        _record_telemetry(timing)

    def snapshot(self, limit: int = 50) -> dict[str, Any]:
        with self._lock:
            devices = [m.to_dict() for m in self._devices.values()]
            samples = [t.to_dict() for t in list(self._samples)[-limit:]]

        totals = {
            "dispatched": sum(d["dispatched"] for d in devices),
            "completed": sum(d["completed"] for d in devices),
            "failed": sum(d["failed"] for d in devices),
            "rejected": sum(d["rejected"] for d in devices),
            "cancelled": sum(d["cancelled"] for d in devices),
            "timed_out": sum(d["timed_out"] for d in devices),
        }
        settled = totals["completed"] + totals["failed"] + totals["timed_out"]
        totals["failure_rate"] = (
            round((totals["failed"] + totals["timed_out"]) / settled, 4) if settled else 0.0
        )
        return {"devices": devices, "totals": totals, "recent": samples}

    def clear(self) -> None:
        with self._lock:
            self._devices.clear()
            self._samples.clear()


def _record_telemetry(timing: TaskTiming) -> None:
    """One row per remote task, for the future learning layer (step 41).

    Deliberately not learning: nothing reads these back to choose a device.
    Phase 19 is where routing may be learned; this is the honest dataset it
    would train on, collected now so that phase has a history to start from.
    """
    try:
        from intelligence.telemetry import StageTiming, TaskOutcome, learning_log

        learning_log.record(
            TaskOutcome(
                task_id=timing.task_id,
                goal=timing.action,
                application="",
                strategy=f"remote:{timing.kind}",
                complexity="remote_task",
                tools=[timing.action] if timing.kind == "tool" else [],
                step_count=1,
                completed_count=1 if timing.success else 0,
                failed_count=0 if timing.success else 1,
                success=timing.success,
                verification=timing.verification.lower()
                if timing.verification.lower() in {"pass", "fail", "uncertain"}
                else "unknown",
                # Nothing measured a confidence for a remote task, so it stays
                # null rather than being defaulted into the training set.
                confidence=None,
                timings=StageTiming(
                    execution_ms=timing.execution_ms, total_ms=timing.total_ms
                ),
                # Device *ids*, not names or addresses: an id is opaque, a
                # hostname is often a person's name and their employer's.
                environment={
                    "target_device": timing.target_device,
                    "source_device": timing.source_device,
                    "network_ms": timing.network_ms,
                    "dispatch_ms": timing.dispatch_ms,
                },
            )
        )
    except Exception as exc:  # noqa: BLE001 - telemetry must never fail a task
        log.debug("could not record remote task telemetry: %s", exc)


metrics = DistributedMetrics()
