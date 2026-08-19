"""Nexus intelligent routing (phase 19).

What capability, which model, where it runs, on which device, at what cost,
with what latency, under what privacy requirement. One decision, made in an
order that is itself the security property.

``models``
    The vocabulary: objectives, destinations, requirements, candidates and the
    decision — which always carries what was rejected and why.
``health``
    Measured condition of providers, devices and this machine, assembled from
    records phases 11 and 14 already keep. Unmeasured is never scored as good.
``compute``
    Whether a workload fits here: CPU, RAM, GPU, VRAM and current load. No
    workload migration, and no assumed capacity.
``devices``
    Which trusted machine takes a task. Capability, trust and availability are
    hard filters; hardware is one scored axis afterwards, so the machine with
    the most GPU does not win by having it.
``engine``
    Hard constraints eliminate, scoring orders, low confidence falls back to a
    deterministic local-first order, and a decision with no legal destination
    is a refusal rather than the least-bad option.
``manager``
    The lifecycle and the API-facing surface.

Two rules. **Routing cannot widen anything**: it chooses between destinations
that are each independently gated by policy, permission, device trust and
verification, and it consults none of those gates' decisions. **Credentials
never reach it**: it reads whether a provider is configured, never the key.
"""

from __future__ import annotations

from routing.engine import route, route_for
from routing.health import Health, HealthReport, report
from routing.manager import manager
from routing.models import (
    Capability,
    CostClass,
    Destination,
    Objective,
    RoutingDecision,
    TaskRequirements,
)

__all__ = [
    "route",
    "route_for",
    "Health",
    "HealthReport",
    "report",
    "manager",
    "Capability",
    "CostClass",
    "Destination",
    "Objective",
    "RoutingDecision",
    "TaskRequirements",
]
