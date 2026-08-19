"""Workflow API (phase 12, step 42).

Every endpoint the spec lists, over the manager rather than over the engine or
the store directly — so the conflict, permission and concurrency gates cannot be
bypassed by calling the layer underneath them.

On authorisation: Nexus binds to localhost and has no user accounts; the
security model is the policy engine, the permission broker and the audit log,
all of which sit *below* this router and see workflow traffic identically to
any other. There is deliberately no separate workflow authorisation layer,
because a second one that could disagree with the first would be a way around
it. What this router does enforce is that nothing here is a shortcut: a run
started over HTTP passes through `manager.start` exactly as a scheduled one
does, definitions are re-derived from the registry on save so a posted JSON
body cannot claim its own risk or permissions, and mutating a workflow always
produces a new version rather than editing one a run may be using.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from workflows import templates as template_catalogue
from workflows.manager import manager
from workflows.models import Permission, Workflow
from workflows.notifications import notifications
from workflows.planner import PlanningRefused, explain, explain_step, planner
from workflows.scheduler import scheduler
from workflows.store import executions as execution_store
from workflows.validator import validate

router = APIRouter(prefix="/api/workflows", tags=["workflows"])


def _load(workflow_id: str) -> Workflow:
    workflow = manager.get(workflow_id)
    if workflow is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown workflow '{workflow_id}'")
    return workflow


# ---------------------------------------------------------------------------
# Definitions
# ---------------------------------------------------------------------------


class WorkflowBody(BaseModel):
    """A workflow definition as JSON.

    Loose on purpose: `Workflow.from_dict` is the one parser, and it drops
    unknown enum values rather than raising, so a body from an older client
    degrades instead of 500ing. Risk and permissions in the body are ignored —
    `manager` re-derives them from the registry.
    """

    workflow: dict[str, Any] = Field(description="The workflow definition")


@router.get("")
async def list_workflows() -> dict[str, Any]:
    found = manager.list()
    return {
        "workflows": [
            {
                **w.to_dict(),
                "valid": validate(w).valid,
                "explanation": explain(w)["summary"],
            }
            for w in found
        ],
        "count": len(found),
        "active_runs": manager.active,
    }


@router.get("/status")
async def workflow_status() -> dict[str, Any]:
    """Schedules, triggers, watchers and what is running right now."""
    return {**manager.status(), "notifications": notifications.recent(limit=30)}


@router.get("/templates")
async def list_templates() -> dict[str, Any]:
    return {"templates": template_catalogue.catalogue()}


@router.post("/templates/{key}")
async def create_from_template(key: str) -> dict[str, Any]:
    template = template_catalogue.get(key)
    if template is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown template '{key}'")

    workflow, warning = await manager.create(template.instantiate())
    if workflow is None:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, warning)
    return {"workflow": workflow.to_dict(), "warning": warning, "from_template": key}


@router.post("")
async def create_workflow(body: WorkflowBody) -> dict[str, Any]:
    workflow, warning = await manager.create(Workflow.from_dict(body.workflow))
    if workflow is None:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, warning)
    return {"workflow": workflow.to_dict(), "warning": warning}


@router.get("/{workflow_id}")
async def get_workflow(workflow_id: str, version: int | None = None) -> dict[str, Any]:
    from workflows.store import workflows as store

    workflow = manager.get(workflow_id, version)
    if workflow is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown workflow '{workflow_id}'")
    return {
        **workflow.to_dict(),
        "validation": validate(workflow).to_dict(),
        "explanation": explain(workflow),
        "versions": store.versions(workflow_id),
    }


@router.put("/{workflow_id}")
async def update_workflow(workflow_id: str, body: WorkflowBody) -> dict[str, Any]:
    """Save a new version. The running definition is never edited in place."""
    _load(workflow_id)
    incoming = Workflow.from_dict({**body.workflow, "workflow_id": workflow_id})
    workflow, error = await manager.update(incoming)
    if workflow is None:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, error)
    return {"workflow": workflow.to_dict(), "version": workflow.version}


@router.delete("/{workflow_id}")
async def delete_workflow(workflow_id: str) -> dict[str, Any]:
    _load(workflow_id)
    if not await manager.delete(workflow_id):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "This workflow is running. Cancel the run before deleting it.",
        )
    return {"workflow_id": workflow_id, "deleted": True}


@router.get("/{workflow_id}/explain")
async def explain_workflow(workflow_id: str, step_id: str | None = None) -> dict[str, Any]:
    """A safe, structural account. Never model reasoning (step 36)."""
    workflow = _load(workflow_id)
    if step_id:
        return {"step_id": step_id, "explanation": explain_step(workflow, step_id)}
    return explain(workflow)


# ---------------------------------------------------------------------------
# AI creation and editing (steps 34, 35)
# ---------------------------------------------------------------------------


class DesignRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    save: bool = Field(
        default=False,
        description="Save the draft. It is still only a draft; enabling is separate.",
    )


@router.post("/design")
async def design_workflow(body: DesignRequest) -> dict[str, Any]:
    """Draft a workflow from a sentence. Executes nothing (step 3)."""
    try:
        result = await planner.from_text(body.text)
    except PlanningRefused as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    payload = result.to_dict()
    if body.save and result.ready:
        saved, warning = await manager.create(result.workflow)
        payload["saved"] = saved is not None
        payload["warning"] = warning
    else:
        payload["saved"] = False
    return payload


class EditRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=1000)
    save: bool = False


@router.post("/{workflow_id}/edit")
async def edit_workflow(workflow_id: str, body: EditRequest) -> dict[str, Any]:
    """Apply a natural-language edit, producing a new version (step 35)."""
    workflow = _load(workflow_id)
    try:
        result = await planner.edit(workflow, body.instruction)
    except PlanningRefused as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    payload = result.to_dict()
    if body.save and result.ready:
        saved, error = await manager.update(result.workflow)
        payload["saved"] = saved is not None
        payload["warning"] = error
    else:
        payload["saved"] = False
    return payload


# ---------------------------------------------------------------------------
# Permissions, enable, disable (steps 13, 32)
# ---------------------------------------------------------------------------


class GrantRequest(BaseModel):
    permissions: list[str] = Field(default_factory=list)


@router.post("/{workflow_id}/permissions")
async def grant_permissions(workflow_id: str, body: GrantRequest) -> dict[str, Any]:
    _load(workflow_id)
    wanted: list[Permission] = []
    for raw in body.permissions:
        try:
            wanted.append(Permission(raw))
        except ValueError:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST, f"'{raw}' is not a known permission"
            ) from None

    ok, message = await manager.grant(workflow_id, wanted)
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, message)
    workflow = _load(workflow_id)
    return {
        "workflow_id": workflow_id,
        "message": message,
        "approved": [p.value for p in workflow.approved_permissions],
        "outstanding": [p.value for p in workflow.unapproved_permissions],
    }


@router.post("/{workflow_id}/enable")
async def enable_workflow(workflow_id: str) -> dict[str, Any]:
    _load(workflow_id)
    ok, message = await manager.enable(workflow_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"workflow_id": workflow_id, "enabled": True, "message": message}


@router.post("/{workflow_id}/disable")
async def disable_workflow(workflow_id: str) -> dict[str, Any]:
    _load(workflow_id)
    ok, message = await manager.disable(workflow_id)
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, message)
    return {"workflow_id": workflow_id, "enabled": False, "message": message}


# ---------------------------------------------------------------------------
# Running (steps 12, 16, 32)
# ---------------------------------------------------------------------------


class RunRequest(BaseModel):
    force: bool = Field(
        default=False,
        description="Run despite a detected conflict. The user's explicit override.",
    )


@router.post("/{workflow_id}/dry-run")
async def dry_run_workflow(workflow_id: str) -> dict[str, Any]:
    """Report what would happen. Executes nothing (step 12)."""
    report = await manager.dry_run(workflow_id)
    if report is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown workflow '{workflow_id}'")
    return report


@router.post("/{workflow_id}/run")
async def run_workflow(workflow_id: str, body: RunRequest | None = None) -> dict[str, Any]:
    _load(workflow_id)
    result = await manager.start(
        workflow_id, reason="manual", force=bool(body.force) if body else False
    )
    if not result.started:
        # A refused run is a 409 with the reason, not a 500: being told "another
        # workflow is driving the desktop" is a normal answer.
        raise HTTPException(status.HTTP_409_CONFLICT, detail=result.to_dict())
    return result.to_dict()


@router.post("/executions/{execution_id}/pause")
async def pause_run(execution_id: str) -> dict[str, Any]:
    ok, message = await manager.pause(execution_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"execution_id": execution_id, "paused": True, "message": message}


@router.post("/executions/{execution_id}/resume")
async def resume_run(execution_id: str) -> dict[str, Any]:
    ok, message = await manager.resume(execution_id)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"execution_id": execution_id, "resumed": True, "message": message}


@router.post("/executions/{execution_id}/cancel")
async def cancel_run(execution_id: str) -> dict[str, Any]:
    ok, message = await manager.cancel(execution_id)
    if not ok:
        raise HTTPException(status.HTTP_404_NOT_FOUND, message)
    return {"execution_id": execution_id, "cancelled": True, "message": message}


class ApprovalBody(BaseModel):
    approved: bool


@router.post("/executions/{execution_id}/approve")
async def approve_run(execution_id: str, body: ApprovalBody) -> dict[str, Any]:
    ok, message = await manager.approve(execution_id, body.approved)
    if not ok:
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    return {"execution_id": execution_id, "approved": body.approved, "message": message}


@router.get("/executions/{execution_id}")
async def get_execution(execution_id: str) -> dict[str, Any]:
    execution = manager.execution(execution_id)
    if execution is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown run '{execution_id}'")
    return execution.to_dict()


@router.get("/{workflow_id}/history")
async def workflow_history(
    workflow_id: str, limit: int = Query(default=50, ge=1, le=500)
) -> dict[str, Any]:
    """Finished runs of this workflow (step 25)."""
    _load(workflow_id)
    rows = execution_store.history(limit=limit, workflow_id=workflow_id)
    return {"workflow_id": workflow_id, "history": rows, "count": len(rows)}


@router.get("/{workflow_id}/schedule")
async def workflow_schedule(workflow_id: str) -> dict[str, Any]:
    _load(workflow_id)
    entry = next(
        (e for e in scheduler.snapshot() if e.get("workflow_id") == workflow_id), None
    )
    return {"workflow_id": workflow_id, "schedule": entry, "missed": scheduler.missed()}
