"""Routing endpoints (phase 19).

Read-only. Routing decides *where* work would run; it never runs it, so there
is no endpoint here that executes anything.

`POST /decide` is the useful one: it returns the full decision — the chosen
destination, the confidence, the fallback chain, every rejected candidate with
its reason, and the hard constraints that shaped the outcome. That transparency
is the point. A router whose answer cannot be inspected is a router nobody can
debug when it sends work somewhere surprising.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/routing", tags=["routing"])


@router.get("/status")
async def routing_status() -> dict[str, Any]:
    from routing.manager import manager

    return manager.status()


@router.get("/health")
async def health() -> dict[str, Any]:
    from routing.health import report

    return report().to_dict()


@router.get("/compute")
async def compute() -> dict[str, Any]:
    from routing.compute import snapshot

    return snapshot().to_dict()


class VRAMQuery(BaseModel):
    vram_mb: int = Field(default=0, ge=0, le=1_000_000)
    ram_mb: int = Field(default=0, ge=0, le=10_000_000)
    require_gpu: bool = False


@router.post("/compute/fits")
async def fits(payload: VRAMQuery) -> dict[str, Any]:
    from routing.compute import can_run

    return can_run(
        vram_mb=payload.vram_mb, ram_mb=payload.ram_mb, require_gpu=payload.require_gpu
    ).to_dict()


class DecideRequest(BaseModel):
    capability: str = Field(default="reasoning", max_length=40)
    objective: str = Field(default="balanced", max_length=40)
    data_classes: list[str] = Field(default_factory=list)
    privacy_sensitive: bool = False
    vram_mb: int = Field(default=0, ge=0, le=1_000_000)
    latency_budget_ms: int | None = Field(default=None, ge=0, le=600_000)
    target_device: str = Field(default="", max_length=80)
    description: str = Field(default="", max_length=300)


@router.post("/decide")
async def decide(payload: DecideRequest) -> dict[str, Any]:
    from intelligence.routing import DataClass
    from routing.engine import route_for
    from routing.models import Capability, Objective

    try:
        capability = Capability(payload.capability)
        objective = Objective(payload.objective)
        data_classes = [DataClass(value) for value in payload.data_classes] or None
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None

    decision = route_for(
        capability,
        objective=objective,
        data_classes=data_classes,
        privacy_sensitive=payload.privacy_sensitive,
        vram_mb=payload.vram_mb,
        latency_budget_ms=payload.latency_budget_ms,
        target_device=payload.target_device,
        description=payload.description,
    )
    return decision.to_dict()


class DeviceQuery(BaseModel):
    capabilities: list[str] = Field(default_factory=list)
    needs_gpu: bool = False


@router.post("/devices")
async def devices(payload: DeviceQuery) -> dict[str, Any]:
    """Which trusted device would take this, and why the others would not."""
    from routing.devices import select

    return select(
        capabilities=payload.capabilities, needs_gpu=payload.needs_gpu
    ).to_dict()


@router.get("/objectives")
async def objectives() -> dict[str, Any]:
    from routing.models import OBJECTIVE_WEIGHTS, Objective

    return {
        "objectives": [
            {
                "objective": objective.value,
                "weights": OBJECTIVE_WEIGHTS[objective],
                "note": (
                    "privacy_first is a hard constraint: it keeps work on this "
                    "machine rather than merely preferring to"
                )
                if objective is Objective.PRIVACY_FIRST
                else "",
            }
            for objective in Objective
        ]
    }
