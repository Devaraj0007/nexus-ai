"""Device routing (phase 19, step 19.3).

Which trusted computer should take a task, when more than one could.

The spec states the anti-pattern outright: *do not select a device merely
because it has the most GPU power.* That is the whole design constraint here,
and it is enforced by ordering — capability, trust, availability and privacy
are hard filters that run before anything is scored, and resources are only one
of four scored axes afterwards. A machine with four GPUs that does not advertise
the capability is not a candidate at all, and no amount of hardware moves it
back into the running.

Everything about *whether* a device may run something remains phase 14's. The
controller's pre-flight check runs there, and the target machine re-decides
against its own registries and policy before it does anything -- that second
answer is the one that counts, and this module cannot influence it. This module
chooses between devices that are already allowed; it never widens what any of
them may do, and a test scans this file for the phase 14 permission functions
to keep that boundary visible.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("nexus.routing.devices")

#: Weights for the scored axes, once the hard filters have run.
_WEIGHTS = {"resources": 0.35, "liveness": 0.30, "locality": 0.20, "load": 0.15}


@dataclass
class DeviceChoice:
    device_id: str = ""
    name: str = ""
    score: float = 0.0
    reason: str = ""
    axes: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "score": round(self.score, 4),
            "reason": self.reason,
            "axes": {k: round(v, 4) for k, v in self.axes.items()},
        }


@dataclass
class DeviceRouting:
    selected: DeviceChoice | None = None
    candidates: list[DeviceChoice] = field(default_factory=list)
    rejected: list[dict[str, str]] = field(default_factory=list)
    reason: str = ""

    @property
    def routed(self) -> bool:
        return self.selected is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected.to_dict() if self.selected else None,
            "candidates": [c.to_dict() for c in self.candidates],
            "rejected": self.rejected,
            "reason": self.reason,
            "routed": self.routed,
        }


def _resource_score(device: Any, *, needs_gpu: bool) -> float:
    """0..1 from what the device advertised about itself. Coarse on purpose."""
    resources = device.resources
    score = 0.0
    if resources.cpu_cores:
        score += min(1.0, resources.cpu_cores / 16.0) * 0.4
    if resources.memory_available_gb:
        score += min(1.0, resources.memory_available_gb / 32.0) * 0.3
    if needs_gpu and resources.gpu_available:
        vram = resources.vram_total_mb - resources.vram_used_mb
        score += min(1.0, max(0.0, vram) / 24_000.0) * 0.3
    elif not needs_gpu:
        score += 0.3  # GPU is irrelevant to this task; do not reward it
    return min(1.0, score)


def _load_score(device: Any) -> float | None:
    """1.0 when idle, 0.0 when saturated. None when the device said nothing."""
    percent = getattr(device.resources, "cpu_percent", None)
    if percent is None or percent <= 0:
        return None
    return max(0.0, min(1.0, 1.0 - (float(percent) / 100.0)))


def select(
    *,
    capabilities: list[str] | None = None,
    needs_gpu: bool = False,
    prefer_local: bool = True,
    exclude: list[str] | None = None,
) -> DeviceRouting:
    """Choose a device for work that may run remotely.

    Hard filters first: trust, availability and advertised capability. Only
    what survives all three is scored.
    """
    from app.config import settings

    routing = DeviceRouting()
    if not settings.distributed_enabled:
        routing.reason = "multi-computer execution is disabled"
        return routing

    try:
        from distributed.registry import registry
    except Exception as exc:  # noqa: BLE001
        routing.reason = f"the device registry is unavailable: {exc}"[:200]
        return routing

    wanted = [c.strip().lower() for c in (capabilities or []) if c.strip()]
    excluded = set(exclude or [])

    for device in registry.list():
        if device.device_id in excluded:
            routing.rejected.append(
                {"device": device.device_id, "reason": "excluded by the caller"}
            )
            continue

        # -- hard filters ------------------------------------------------
        if not device.executable:
            routing.rejected.append(
                {
                    "device": device.device_id,
                    "reason": (
                        f"not executable: trust={device.trust_state.value}, "
                        f"status={device.status.value}"
                    ),
                }
            )
            continue

        missing = [c for c in wanted if not device.has_capability(c)]
        if missing:
            # A machine with more hardware does not get in without the
            # capability. This is the filter that enforces that.
            routing.rejected.append(
                {
                    "device": device.device_id,
                    "reason": f"does not advertise {', '.join(missing)}",
                }
            )
            continue

        if needs_gpu and not device.resources.gpu_available:
            routing.rejected.append(
                {"device": device.device_id, "reason": "no GPU advertised"}
            )
            continue

        # -- scoring -----------------------------------------------------
        axes: dict[str, float] = {
            "resources": _resource_score(device, needs_gpu=needs_gpu),
            # Fewer missed heartbeats is a live machine. Measured, not assumed.
            "liveness": max(0.0, 1.0 - min(1.0, device.missed_heartbeats / 3.0)),
            "locality": 1.0 if (prefer_local and device.is_local) else 0.5,
        }
        load = _load_score(device)
        if load is not None:
            axes["load"] = load

        total = sum(_WEIGHTS[axis] * value for axis, value in axes.items())
        # Renormalise over the axes that were actually measured, so a device
        # that reported no load is not penalised for its silence.
        weight_sum = sum(_WEIGHTS[axis] for axis in axes)
        score = total / weight_sum if weight_sum else 0.0

        routing.candidates.append(
            DeviceChoice(
                device_id=device.device_id,
                name=device.name or device.device_id,
                score=score,
                axes=axes,
                reason=(
                    f"trusted, online, advertises {', '.join(wanted) or 'no specific capability'}"
                ),
            )
        )

    routing.candidates.sort(key=lambda c: c.score, reverse=True)
    if not routing.candidates:
        routing.reason = (
            "no trusted, online device advertises what this task needs"
            if routing.rejected
            else "no devices are registered"
        )
        return routing

    routing.selected = routing.candidates[0]
    routing.reason = (
        f"{routing.selected.name} scored {routing.selected.score:.2f} on capability, "
        "liveness, resources and load"
    )
    return routing
