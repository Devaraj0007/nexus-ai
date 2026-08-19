"""Routing lifecycle and surface (phase 19).

Thin on purpose: the decision lives in `routing.engine`, the measurements in
`routing.health`, and this is what the API and the kernel call.

`startup` reports what destinations exist right now. It probes nothing and
changes nothing — a router that warmed up connections at boot would be making
network calls the operator never asked for.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("nexus.routing")


class RoutingManager:
    def status(self) -> dict[str, Any]:
        from routing.compute import snapshot
        from routing.health import report

        health = report()
        return {
            "health": health.to_dict(),
            "compute": snapshot().to_dict(),
            "objectives": [o.value for o in _objectives()],
        }

    def decide(self, **kwargs: Any) -> dict[str, Any]:
        from routing.engine import route_for

        return route_for(**kwargs).to_dict()

    def startup(self) -> dict[str, Any]:
        from app.config import settings
        from routing.health import report

        health = report()
        destinations = ["local"]
        if health.providers.get("nvidia") and health.providers["nvidia"].available:
            destinations.append("nvidia")
        if settings.distributed_enabled and health.devices:
            destinations.append(f"{len(health.devices)} device(s)")
        return {
            "destinations": destinations,
            "gpu": health.gpu.get("present", False),
            "providers": {k: v.available for k, v in health.providers.items()},
        }


def _objectives():
    from routing.models import Objective

    return list(Objective)


manager = RoutingManager()
