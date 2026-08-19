"""Task inspection, cancellation and permission resolution."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from agent.graph import runtime
from agent.state import TaskRecord
from security.audit import audit
from security.permissions import permission_broker

router = APIRouter(prefix="/api", tags=["tasks"])


@router.get("/tasks")
async def list_tasks(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
    return {
        "tasks": runtime.list_tasks(limit=limit),
        "active_task_id": runtime.active_task_id,
    }


@router.get("/tasks/{task_id}")
async def get_task(task_id: str) -> dict[str, Any]:
    record = runtime.get(task_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown task '{task_id}'")
    if isinstance(record, TaskRecord):
        return record.to_dict()
    return record  # already a dict from persisted history


@router.post("/tasks/{task_id}/cancel")
async def cancel_task(task_id: str) -> dict[str, Any]:
    cancelled = await runtime.cancel(task_id)
    if not cancelled:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown task '{task_id}'")
    return {"task_id": task_id, "cancelled": True}


@router.post("/tasks/cancel-all")
async def cancel_all() -> dict[str, Any]:
    return {"cancelled": await runtime.cancel_all()}


@router.get("/tasks/interrupted")
async def interrupted_tasks() -> dict[str, Any]:
    """Tasks a previous process did not finish.

    Reported, never resumed automatically: after a crash the desktop is in an
    unknown state, and replaying actions into it is exactly the thing not to do.
    """
    from agent.checkpoint import checkpoints

    entries = [c for c in checkpoints.all() if c.state == "interrupted"]
    return {
        "interrupted": [
            {**c.to_dict(), "summary": c.summary(), "resumable": c.resumable} for c in entries
        ],
        "count": len(entries),
    }


@router.post("/tasks/interrupted/{task_id}/resume")
async def resume_interrupted(task_id: str) -> dict[str, Any]:
    """Resume an interrupted task, on the user's explicit instruction.

    Resubmitted as a *new* task that re-plans and re-observes from scratch. The
    old plan's remaining steps are not replayed: they were written against a
    desktop that no longer exists.
    """
    from agent.checkpoint import checkpoints

    entry = checkpoints.read(task_id)
    if entry is None or entry.state != "interrupted":
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No interrupted task '{task_id}'")

    record = await runtime.submit(entry.request, source="resume")
    checkpoints.clear(task_id)
    return {"task_id": record.task_id, "resumed_from": task_id, "status": record.status.value}


@router.delete("/tasks/interrupted/{task_id}")
async def discard_interrupted(task_id: str) -> dict[str, Any]:
    from agent.checkpoint import checkpoints

    if checkpoints.read(task_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No checkpoint for '{task_id}'")
    checkpoints.clear(task_id)
    return {"task_id": task_id, "discarded": True}


@router.get("/queue")
async def get_queue() -> dict[str, Any]:
    """What is waiting, in the order it will run."""
    from agent.queue import queue as task_queue

    return {
        "queue": runtime.queue_snapshot(),
        "depth": task_queue.depth,
        "active_task_id": runtime.active_task_id,
    }


@router.post("/tasks/{task_id}/pause")
async def pause_task(task_id: str) -> dict[str, Any]:
    """Hold a queued task back. A running task cannot be paused — stopping
    automation mid-gesture is a cancel, not a pause."""
    if not runtime.pause(task_id):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Task '{task_id}' is not waiting in the queue; only queued tasks can be paused",
        )
    return {"task_id": task_id, "paused": True}


@router.post("/tasks/{task_id}/resume")
async def resume_task(task_id: str) -> dict[str, Any]:
    if not runtime.resume(task_id):
        raise HTTPException(status.HTTP_409_CONFLICT, f"Task '{task_id}' is not paused")
    return {"task_id": task_id, "resumed": True}


class PriorityChange(BaseModel):
    priority: str = Field(description="low | normal | high | urgent")


@router.post("/tasks/{task_id}/priority")
async def reprioritise_task(task_id: str, payload: PriorityChange) -> dict[str, Any]:
    if not runtime.prioritise(task_id, payload.priority):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Task '{task_id}' has already started or finished; its priority is fixed",
        )
    return {"task_id": task_id, "priority": payload.priority}


@router.post("/tasks/{task_id}/retry")
async def retry_task(task_id: str) -> dict[str, Any]:
    record = await runtime.retry(task_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown task '{task_id}'")
    return {"task_id": record.task_id, "retry_of": task_id, "status": record.status.value}


class StopRequest(BaseModel):
    reason: str = Field(default="operator requested stop", max_length=200)


@router.post("/stop")
async def stop_everything(payload: StopRequest | None = None) -> dict[str, Any]:
    """Emergency stop: cancel tasks, release held keys, close the browser,
    stop listening, and deny outstanding prompts. Always returns 200 — a stop
    button that can fail with an error is not a stop button."""
    from agent.emergency import emergency_stop

    reason = payload.reason if payload else "operator requested stop"
    return await emergency_stop(reason)


class PermissionAnswer(BaseModel):
    approved: bool
    remember: bool = Field(
        default=False, description="Auto-approve this tool at this risk level for the session"
    )


@router.get("/permissions")
async def pending_permissions() -> dict[str, Any]:
    return {"pending": permission_broker.pending}


@router.post("/permissions/{request_id}")
async def resolve_permission(request_id: str, answer: PermissionAnswer) -> dict[str, Any]:
    resolved = await permission_broker.resolve(
        request_id, answer.approved, remember=answer.remember
    )
    if not resolved:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"Permission request '{request_id}' is unknown or already answered",
        )
    return {"request_id": request_id, "approved": answer.approved}


@router.delete("/permissions/session-grants")
async def clear_session_grants() -> dict[str, Any]:
    permission_broker.clear_session_grants()
    return {"cleared": True}


@router.get("/audit")
async def get_audit(
    limit: int = Query(default=200, ge=1, le=1000),
    task_id: str | None = None,
) -> dict[str, Any]:
    return {"entries": audit.tail(limit=limit, task_id=task_id)}
