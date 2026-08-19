"""Kernel API (section 22).

`/api/kernel/*` -- execute, inspect, cancel, pause, resume, history, metrics.

`/api/command` is extended rather than duplicated: it takes `engine="kernel"`
and routes the same text command through this pipeline, so there is one command
endpoint rather than two that drift.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from kernel.capabilities import catalogue
from kernel.core import kernel
from kernel.models import ExecutionKind, KernelLimits
from kernel.store import store
from kernel.telemetry import metrics
from security.input_sanitizer import sanitise_user_input, summarise_findings

router = APIRouter(prefix="/api/kernel", tags=["kernel"])


class LimitsPayload(BaseModel):
    max_runtime_seconds: float | None = Field(default=None, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    max_retries: int | None = Field(default=None, ge=0)
    max_tool_calls: int | None = Field(default=None, gt=0)
    max_parallel: int | None = Field(default=None, gt=0)

    def merged(self) -> KernelLimits:
        base = KernelLimits()
        return KernelLimits(
            max_runtime_seconds=self.max_runtime_seconds or base.max_runtime_seconds,
            max_steps=self.max_steps or base.max_steps,
            max_retries=base.max_retries if self.max_retries is None else self.max_retries,
            max_tool_calls=self.max_tool_calls or base.max_tool_calls,
            max_parallel=self.max_parallel or base.max_parallel,
        ).clamped()


class ExecuteRequest(BaseModel):
    """One request shape for every kind of execution.

    Exactly which fields matter depends on `kind`; the kernel validates the
    combination, so a request naming a skill it does not have comes back as a
    `CAPABILITY_UNAVAILABLE` result rather than a 422.
    """

    request: str = Field(default="", max_length=4000)
    kind: Literal["direct", "tool", "skill", "workflow", "remote", "desktop"] = "direct"
    source: Literal["text", "voice", "api"] = "api"
    tool: str = Field(default="", max_length=120)
    skill_id: str = Field(default="", max_length=120)
    workflow_id: str = Field(default="", max_length=120)
    target_device: str = Field(default="", max_length=120)
    parameters: dict[str, Any] = Field(default_factory=dict)
    limits: LimitsPayload | None = None
    #: Wait for the result instead of returning as soon as it is accepted.
    wait: bool = False


@router.post("/execute")
async def execute(payload: ExecuteRequest) -> dict[str, Any]:
    kind = ExecutionKind(payload.kind)

    warnings: list[str] = []
    request_text = payload.request
    if request_text:
        sanitised = sanitise_user_input(request_text)
        if not sanitised.text:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "The request was empty.")
        request_text = sanitised.text
        if sanitised.findings:
            warnings.append(
                "Input contains instruction-like patterns "
                f"({summarise_findings(sanitised.findings)}). It is treated as data; "
                "every action still passes the policy gate."
            )
    elif kind is ExecutionKind.DIRECT:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "A direct execution needs a request."
        )

    limits = payload.limits.merged() if payload.limits else None

    if payload.wait:
        result = await kernel.execute(
            request_text,
            kind=kind,
            source=payload.source,
            tool=payload.tool,
            skill_id=payload.skill_id,
            workflow_id=payload.workflow_id,
            target_device=payload.target_device,
            parameters=payload.parameters,
            limits=limits,
        )
        return {"accepted": True, "warnings": warnings, "result": result.to_dict()}

    context = await kernel.submit(
        request_text,
        kind=kind,
        source=payload.source,
        tool=payload.tool,
        skill_id=payload.skill_id,
        workflow_id=payload.workflow_id,
        target_device=payload.target_device,
        parameters=payload.parameters,
        limits=limits,
    )
    return {
        "accepted": True,
        "warnings": warnings,
        "execution_id": context.execution_id,
        "state": context.state.value,
    }


@router.get("/executions")
async def list_executions(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
    return {"active": kernel.active(), "history": kernel.history(limit=limit)}


@router.get("/capabilities")
async def list_capabilities() -> dict[str, Any]:
    return catalogue()


@router.get("/metrics")
async def kernel_metrics() -> dict[str, Any]:
    return metrics.snapshot()


@router.get("/interrupted")
async def interrupted() -> dict[str, Any]:
    """Executions a previous process did not settle.

    Reported, never resumed: after a crash the desktop is in an unknown state,
    and replaying actions into it is the one thing not to do.
    """
    rows = [
        row
        for row in store.history(limit=200)
        if str(row.get("status", "")) == "INTERRUPTED"
    ]
    return {"interrupted": rows, "count": len(rows)}


@router.get("/executions/{execution_id}")
async def get_execution(execution_id: str) -> dict[str, Any]:
    snapshot = kernel.snapshot(execution_id)
    if snapshot is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown execution '{execution_id}'")
    return snapshot


@router.get("/executions/{execution_id}/state")
async def get_state(execution_id: str) -> dict[str, Any]:
    context = kernel.get(execution_id)
    if context is None:
        stored = store.find(execution_id)
        if stored is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown execution '{execution_id}'")
        return {
            "execution_id": execution_id,
            "state": stored.get("state", ""),
            "status": stored.get("status", ""),
            "live": False,
        }
    return {
        "execution_id": execution_id,
        "state": context.state.value,
        "paused": context.paused,
        "steps_done": len(context.steps),
        "steps_total": len(context.plan.steps),
        "risk": int(context.risk),
        "device": context.device,
        "live": True,
    }


@router.get("/executions/{execution_id}/result")
async def get_result(execution_id: str) -> dict[str, Any]:
    result = kernel.result(execution_id)
    if result is not None:
        return result.to_dict()
    stored = store.find(execution_id)
    if stored is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown execution '{execution_id}'")
    if "status" not in stored:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"Execution '{execution_id}' has not settled yet"
        )
    return stored


@router.get("/executions/{execution_id}/timeline")
async def get_timeline(execution_id: str) -> dict[str, Any]:
    """The execution timeline (section 24).

    Stage entries and the events the store recorded, in order. Contains no
    model narration: what is here is what happened, not what was thought.
    """
    context = kernel.get(execution_id)
    entries = (
        [t.to_dict() for t in context.timeline]
        if context is not None
        else (store.find(execution_id) or {}).get("timeline", [])
    )
    if context is None and not entries and store.find(execution_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown execution '{execution_id}'")
    return {
        "execution_id": execution_id,
        "timeline": entries,
        "events": store.events(limit=200, execution_id=execution_id),
    }


@router.post("/executions/{execution_id}/cancel")
async def cancel_execution(execution_id: str) -> dict[str, Any]:
    cancelled = await kernel.cancel(execution_id)
    if not cancelled:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown execution '{execution_id}'")
    return {"execution_id": execution_id, "cancelled": True}


@router.post("/executions/{execution_id}/pause")
async def pause_execution(execution_id: str) -> dict[str, Any]:
    paused, detail = await kernel.pause(execution_id)
    if not paused:
        if detail == "no such execution":
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown execution '{execution_id}'")
        # PAUSE_UNSUPPORTED is a real answer, not an error: the caller asked
        # whether this can be paused and the honest reply is no.
        return {"execution_id": execution_id, "paused": False, "reason": detail}
    return {"execution_id": execution_id, "paused": True, "reason": detail}


@router.post("/executions/{execution_id}/resume")
async def resume_execution(execution_id: str) -> dict[str, Any]:
    resumed, detail = await kernel.resume(execution_id)
    if not resumed and detail == "no such execution":
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown execution '{execution_id}'")
    return {"execution_id": execution_id, "resumed": resumed, "reason": detail}


@router.post("/cancel-all")
async def cancel_all() -> dict[str, Any]:
    return {"cancelled": await kernel.cancel_all()}
