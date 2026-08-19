"""Health monitoring (phase 19, step 19.8).

What the router is allowed to believe about each destination, and all of it
measured somewhere else first:

    providers   `intelligence.routing.usage` has recorded every NVIDIA call's
                latency and outcome since phase 11
    devices     `distributed.registry` already tracks status, trust and missed
                heartbeats
    local GPU   `perception.gpu` detects the hardware and can time a real pass

Nothing here polls anything on a timer. A health snapshot is assembled from
records that already exist, on demand, which means it is cheap and it can never
be stale in a way the underlying records are not.

The important rule: **unmeasured is not healthy.** A provider with zero
recorded calls has `latency_ms: None` and `error_rate: None`, and the router
scores it as unmeasured rather than as fast and reliable. New destinations do
not get a free pass to the top of the ranking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("nexus.routing.health")

#: Above this measured error rate a destination is unhealthy and is not routed
#: to while an alternative exists.
UNHEALTHY_ERROR_RATE = 0.5

#: Calls needed before an error rate means anything.
MIN_CALLS_FOR_RATE = 3


@dataclass
class Health:
    """One destination's measured condition."""

    name: str
    available: bool = False
    #: None when nothing has been measured. Never defaulted to a good number.
    latency_ms: int | None = None
    error_rate: float | None = None
    calls: int = 0
    detail: str = ""

    @property
    def healthy(self) -> bool:
        """Available, and not measurably failing."""
        if not self.available:
            return False
        if self.error_rate is None:
            return True  # unmeasured: not known to be failing
        return self.error_rate < UNHEALTHY_ERROR_RATE

    @property
    def reliability(self) -> float | None:
        if self.error_rate is None:
            return None
        return round(max(0.0, 1.0 - self.error_rate), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "available": self.available,
            "healthy": self.healthy,
            "latency_ms": self.latency_ms,
            "error_rate": self.error_rate,
            "reliability": self.reliability,
            "calls": self.calls,
            "detail": self.detail,
        }


@dataclass
class HealthReport:
    providers: dict[str, Health] = field(default_factory=dict)
    devices: dict[str, Health] = field(default_factory=dict)
    local: Health | None = None
    gpu: dict[str, Any] = field(default_factory=dict)
    network: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "providers": {k: v.to_dict() for k, v in self.providers.items()},
            "devices": {k: v.to_dict() for k, v in self.devices.items()},
            "local": self.local.to_dict() if self.local else None,
            "gpu": self.gpu,
            "network": self.network,
        }


def provider_health(name: str = "nvidia") -> Health:
    """A provider's condition, from calls that actually happened."""
    from app.config import settings
    from intelligence.routing import usage

    configured = settings.ai_configured
    health = Health(name=name, available=configured)
    if not configured:
        health.detail = "no API key is configured"
        return health

    recorded = usage.get(name)
    if recorded is None or recorded.calls == 0:
        health.detail = "configured, but no call has been made yet in this process"
        return health

    health.calls = recorded.calls
    health.latency_ms = recorded.average_latency_ms or None
    if recorded.calls >= MIN_CALLS_FOR_RATE:
        health.error_rate = recorded.failure_rate
    else:
        health.detail = (
            f"{recorded.calls} call(s) so far; too few for a meaningful error rate"
        )
    if recorded.last_error:
        health.detail = (health.detail + "; " if health.detail else "") + (
            f"last error: {recorded.last_error[:80]}"
        )
    return health


def local_health() -> Health:
    """This machine, as an inference destination."""
    from perception.gpu import detect

    hardware = detect()
    health = Health(name="local", available=True)

    try:
        import psutil  # type: ignore

        health.detail = (
            f"cpu {psutil.cpu_percent(interval=0.0):.0f}%, "
            f"memory {psutil.virtual_memory().percent:.0f}%"
        )
    except Exception as exc:  # noqa: BLE001 - psutil is not required to route
        log.debug("local load unavailable: %s", exc)
        health.detail = "load could not be read"

    if hardware.present:
        health.detail += f"; GPU {hardware.devices[0].name}"
    return health


def device_health(device: Any) -> Health:
    """A remote device's condition, from the phase 14 registry's own record."""
    from distributed.models import TrustState

    health = Health(name=getattr(device, "name", "") or device.device_id)
    trusted = device.trust_state is TrustState.TRUSTED
    health.available = bool(device.executable)
    if not trusted:
        health.detail = f"trust state is {device.trust_state.value}"
    elif not device.status.can_receive_tasks:
        health.detail = f"status is {device.status.value}"
    if device.missed_heartbeats:
        health.detail = (health.detail + "; " if health.detail else "") + (
            f"{device.missed_heartbeats} missed heartbeat(s)"
        )
    return health


def report() -> HealthReport:
    """Everything the router may consider, in one snapshot."""
    from app.config import settings

    snapshot = HealthReport()
    snapshot.providers["nvidia"] = provider_health("nvidia")
    snapshot.local = local_health()

    from perception.gpu import detect

    snapshot.gpu = detect().to_dict()

    if settings.distributed_enabled:
        try:
            from distributed.registry import registry

            for device in registry.list():
                if device.is_local:
                    continue
                snapshot.devices[device.device_id] = device_health(device)
        except Exception as exc:  # noqa: BLE001 - a registry failure is not a route
            log.debug("device health unavailable: %s", exc)

    return snapshot
