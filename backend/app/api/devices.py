"""Devices and remote tasks API (phase 14, step 34).

Every endpoint the spec lists. All of them go through `distributed.registry`,
`distributed.pairing` and `distributed.dispatch` rather than touching the store
directly, so the trust, capability and permission gates cannot be bypassed by
calling the layer underneath.

Authorisation follows the existing Nexus architecture, as the spec instructs:
the HTTP surface binds to localhost with no user accounts, and the real controls
— the policy engine, the permission broker, the audit log — sit *below* this
router. A second authorisation layer here that could disagree with those would
be a way around them.

The exception, and it is the important one: **`POST /messages` is not a
localhost endpoint.** It is the door another computer knocks on, and it
authenticates every caller by HMAC signature inside `distributed.worker` before
reading anything out of the payload. It is the one route in Nexus that a remote
party is expected to reach, and it grants nothing that the receiving machine's
own policy would not already allow.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from distributed.dispatch import dispatcher
from distributed.manager import manager
from distributed.models import (
    Device,
    DeviceCapability,
    ResourceRef,
    ResourceSummary,
    TaskPriority,
)
from distributed.observability import metrics
from distributed.pairing import broker
from distributed.registry import registry
from distributed.store import heartbeats as heartbeat_store
from distributed.worker import worker

router = APIRouter(prefix="/api/devices", tags=["devices"])


def _load(device_id: str) -> Device:
    device = registry.get(device_id)
    if device is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown device '{device_id}'")
    return device


# ---------------------------------------------------------------------------
# The inbound door (step 17)
# ---------------------------------------------------------------------------


@router.post("/messages")
async def receive_message(request: Request) -> dict[str, Any]:
    """Receive one protocol message from another Nexus.

    Deliberately thin. Authentication, replay checking, authorisation and
    execution all happen in `distributed.worker`, which is also what the
    in-process loopback transport calls — so there is exactly one implementation
    of "what happens when a message arrives", and the tests exercise the same
    one production does.
    """
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001 - a malformed body is a protocol error
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "the message body was not readable JSON"
        ) from None

    if not isinstance(payload, dict):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "a message must be an object")

    return await worker.handle(payload)


# ---------------------------------------------------------------------------
# Pairing (step 6)
# ---------------------------------------------------------------------------


class PairBody(BaseModel):
    device_id: str = Field(min_length=1, max_length=80)
    name: str = ""
    platform: str = ""
    os_version: str = ""
    architecture: str = ""
    nexus_version: str = ""
    address: str = ""


@router.post("/pair")
async def request_pairing(body: PairBody) -> dict[str, Any]:
    """A device asks to join. Creates a request; grants nothing."""
    request_obj, error = await broker.request(
        device_id=body.device_id,
        name=body.name,
        platform=body.platform,
        os_version=body.os_version,
        architecture=body.architecture,
        nexus_version=body.nexus_version,
        address=body.address,
    )
    if request_obj is None:
        raise HTTPException(status.HTTP_409_CONFLICT, error)
    return {"pairing": request_obj.to_dict(), "expires_in_seconds": 300}


@router.get("/pairings")
async def list_pairings() -> dict[str, Any]:
    pending = broker.pending()
    return {"pairings": [p.to_dict() for p in pending], "count": len(pending)}


class ApprovePairingBody(BaseModel):
    capabilities: list[dict[str, Any]] = Field(default_factory=list)
    resource_summary: dict[str, Any] = Field(default_factory=dict)


@router.post("/pairings/{request_id}/approve")
async def approve_pairing(
    request_id: str, body: ApprovePairingBody | None = None
) -> dict[str, Any]:
    """Approve a pairing. Returns the device credential **once**."""
    payload = body or ApprovePairingBody()
    result, error = await broker.approve(
        request_id,
        capabilities=[DeviceCapability.from_dict(c) for c in payload.capabilities] or None,
        resources=(
            ResourceSummary.from_dict(payload.resource_summary)
            if payload.resource_summary
            else None
        ),
    )
    if result is None:
        raise HTTPException(status.HTTP_409_CONFLICT, error)
    return result


@router.post("/pairings/{request_id}/deny")
async def deny_pairing(request_id: str) -> dict[str, Any]:
    ok, message = await broker.deny(request_id)
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, message)
    return {"request_id": request_id, "denied": True, "message": message}


class AdoptBody(BaseModel):
    controller_device_id: str = Field(min_length=1, max_length=80)
    credential: str = Field(min_length=64, max_length=256)


@router.post("/pairings/adopt")
async def adopt_credential(body: AdoptBody) -> dict[str, Any]:
    """Store a credential a controller minted for us (the joining side)."""
    ok, message = broker.adopt(body.controller_device_id, body.credential)
    if not ok:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, message)
    return {"controller_device_id": body.controller_device_id, "paired": True}


# ---------------------------------------------------------------------------
# Remote tasks (steps 10, 11, 24, 25) — before /{device_id} so they resolve
# ---------------------------------------------------------------------------


class SendTaskBody(BaseModel):
    target_device: str = Field(min_length=1, max_length=80)
    tool: str = ""
    skill_id: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    #: Named locations the *target* resolves for itself (step 21).
    resources: dict[str, dict[str, str]] = Field(default_factory=dict)
    priority: str = "normal"
    timeout: float = 120.0
    requested_capabilities: list[str] = Field(default_factory=list)
    #: Send it now, or leave it QUEUED for the caller to dispatch later.
    dispatch: bool = True
    force: bool = Field(
        default=False,
        description="Proceed despite a detected conflict on the target device",
    )


@router.post("/tasks")
async def send_task(body: SendTaskBody) -> dict[str, Any]:
    """Create a remote task, and dispatch it unless asked not to."""
    try:
        priority = TaskPriority(body.priority)
    except ValueError:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"'{body.priority}' is not a priority"
        ) from None

    if bool(body.tool) == bool(body.skill_id):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "a remote task must name exactly one of 'tool' or 'skill_id'",
        )

    task = await dispatcher.create(
        target_device=body.target_device,
        tool=body.tool,
        skill_id=body.skill_id,
        parameters=body.parameters,
        resources={k: ResourceRef.from_dict(v) for k, v in body.resources.items()},
        priority=priority,
        timeout=body.timeout,
        requested_capabilities=body.requested_capabilities,
    )

    if not body.dispatch:
        return {"task": task.to_dict(), "dispatched": False}

    result = await dispatcher.dispatch(task, force=body.force)
    return result.to_dict()


@router.get("/tasks")
async def list_tasks(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    active = dispatcher.active()
    return {
        "active": [t.to_dict() for t in active],
        "recent": [t.to_dict() for t in dispatcher.all(limit=limit)],
        "count": len(active),
    }


@router.get("/tasks/history")
async def task_history(
    limit: int = Query(default=50, ge=1, le=500), device_id: str = ""
) -> dict[str, Any]:
    rows = dispatcher.history(limit=limit, device_id=device_id)
    return {"history": rows, "count": len(rows)}


@router.get("/tasks/{task_id}")
async def get_task(task_id: str) -> dict[str, Any]:
    task = dispatcher.get(task_id)
    if task is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown remote task '{task_id}'")
    from distributed.store import tasks as task_store

    return {**task.to_dict(), "events": task_store.events(limit=50, task_id=task_id)}


@router.post("/tasks/{task_id}/cancel")
async def cancel_task(task_id: str) -> dict[str, Any]:
    ok, message = await dispatcher.cancel(task_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"task_id": task_id, "cancelled": True, "message": message}


@router.post("/tasks/{task_id}/pause")
async def pause_task(task_id: str) -> dict[str, Any]:
    ok, message = await dispatcher.pause(task_id)
    if not ok:
        # PAUSE_UNSUPPORTED is a real answer, not a server error: the device
        # is telling us it cannot freeze this work safely (step 25).
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"task_id": task_id, "paused": True, "message": message}


@router.post("/tasks/{task_id}/resume")
async def resume_task(task_id: str) -> dict[str, Any]:
    result = await dispatcher.resume(task_id)
    if not result.dispatched and not result.task:
        raise HTTPException(status.HTTP_404_NOT_FOUND, result.reason)
    return result.to_dict()


# ---------------------------------------------------------------------------
# Devices (steps 3, 5, 8)
# ---------------------------------------------------------------------------


class RegisterBody(BaseModel):
    device_id: str = Field(min_length=1, max_length=80)
    name: str = ""
    platform: str = ""
    os_version: str = ""
    architecture: str = ""
    nexus_version: str = ""
    address: str = ""
    capabilities: list[dict[str, Any]] = Field(default_factory=list)
    resource_summary: dict[str, Any] = Field(default_factory=dict)


@router.post("")
async def register_device(body: RegisterBody) -> dict[str, Any]:
    """Register a device. It arrives PENDING and executes nothing."""
    device, message = await registry.register(
        device_id=body.device_id,
        name=body.name,
        platform=body.platform,
        os_version=body.os_version,
        architecture=body.architecture,
        nexus_version=body.nexus_version,
        address=body.address,
        capabilities=[DeviceCapability.from_dict(c) for c in body.capabilities] or None,
        resources=(
            ResourceSummary.from_dict(body.resource_summary)
            if body.resource_summary
            else None
        ),
    )
    if device is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, message)
    return {"device": device.to_dict(), "message": message}


@router.get("")
async def list_devices() -> dict[str, Any]:
    devices = registry.list()
    return {
        "devices": [d.to_dict() for d in devices],
        "count": len(devices),
        "status": manager.status(),
    }


@router.get("/status")
async def distributed_status() -> dict[str, Any]:
    return manager.status()


@router.get("/metrics")
async def distributed_metrics(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    """Latency and availability (step 36). Never payloads."""
    return metrics.snapshot(limit=limit)


@router.post("/poll")
async def poll_devices() -> dict[str, Any]:
    """Run one heartbeat round now instead of waiting for the monitor."""
    return await manager.poll_once()


@router.get("/{device_id}")
async def get_device(device_id: str) -> dict[str, Any]:
    """Everything about one device (step 32). Never its credential."""
    device = _load(device_id)
    from distributed.identity import credentials

    return {
        **device.to_dict(),
        # A fingerprint, so both ends can confirm they hold the same credential.
        # The credential itself left the process once, at pairing, and never again.
        "credential_fingerprint": credentials.fingerprint(device_id),
        "has_credential": credentials.has(device_id),
        "active_tasks": [
            t.to_dict() for t in dispatcher.active() if t.target_device == device_id
        ],
        "task_history": dispatcher.history(limit=25, device_id=device_id),
        "heartbeats": heartbeat_store.history(limit=20, device_id=device_id),
    }


class UpdateDeviceBody(BaseModel):
    name: str | None = None
    address: str | None = None
    metadata: dict[str, Any] | None = None


@router.patch("/{device_id}")
async def update_device(device_id: str, body: UpdateDeviceBody) -> dict[str, Any]:
    _load(device_id)
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    ok, message = await registry.update(device_id, **fields)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"device": _load(device_id).to_dict(), "message": message}


@router.delete("/{device_id}")
async def remove_device(device_id: str) -> dict[str, Any]:
    _load(device_id)
    ok, message = await registry.remove(device_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"device_id": device_id, "removed": True}


@router.post("/{device_id}/trust")
async def trust_device(device_id: str) -> dict[str, Any]:
    _load(device_id)
    ok, message = await registry.trust(device_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"device_id": device_id, "trust_state": "TRUSTED", "message": message}


@router.post("/{device_id}/revoke")
async def revoke_device(device_id: str) -> dict[str, Any]:
    _load(device_id)
    ok, message = await registry.revoke(device_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"device_id": device_id, "trust_state": "REVOKED", "message": message}


@router.post("/{device_id}/block")
async def block_device(device_id: str) -> dict[str, Any]:
    _load(device_id)
    ok, message = await registry.block(device_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"device_id": device_id, "trust_state": "BLOCKED", "message": message}


@router.post("/{device_id}/unblock")
async def unblock_device(device_id: str) -> dict[str, Any]:
    _load(device_id)
    ok, message = await registry.unblock(device_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"device_id": device_id, "trust_state": "PENDING", "message": message}


@router.get("/{device_id}/capabilities")
async def device_capabilities(device_id: str) -> dict[str, Any]:
    device = _load(device_id)
    return {
        "device_id": device_id,
        "capabilities": [c.to_dict() for c in device.capabilities],
        "resource_summary": device.resources.to_dict(),
        "applications": device.resources.applications,
    }


@router.get("/{device_id}/status")
async def device_status(device_id: str) -> dict[str, Any]:
    device = _load(device_id)
    return {
        "device_id": device_id,
        "status": device.status.value,
        "trust_state": device.trust_state.value,
        "executable": device.executable,
        "last_seen": device.last_seen,
        "missed_heartbeats": device.missed_heartbeats,
        "stale": registry.is_stale(device),
        "nexus_version": device.nexus_version,
    }


@router.post("/{device_id}/probe")
async def probe_device(device_id: str) -> dict[str, Any]:
    """Ask a device right now whether it is there."""
    _load(device_id)
    answered = await manager.probe(device_id)
    device = _load(device_id)
    return {
        "device_id": device_id,
        "answered": answered,
        "status": device.status.value,
        "last_seen": device.last_seen,
    }


@router.get("/{device_id}/heartbeats")
async def device_heartbeats(
    device_id: str, limit: int = Query(default=50, ge=1, le=500)
) -> dict[str, Any]:
    _load(device_id)
    rows = heartbeat_store.history(limit=limit, device_id=device_id)
    return {"device_id": device_id, "heartbeats": rows, "count": len(rows)}
