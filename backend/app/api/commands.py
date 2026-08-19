"""Command submission — the main entry point for text commands."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from agent.graph import runtime
from automation.registry import registry
from security.input_sanitizer import sanitise_user_input, summarise_findings
from security.policy_engine import policy_engine

router = APIRouter(prefix="/api", tags=["commands"])


class CommandRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    source: Literal["text", "voice", "api"] = "text"
    #: Wait for the task to finish instead of returning immediately.
    wait: bool = False
    #: Which orchestrator runs it. "kernel" is the Phase 15 unified pipeline;
    #: "graph" is the Phase 7 agent runtime and remains the default so an
    #: existing client's response shape does not change under it.
    engine: Literal["graph", "kernel"] = "graph"


class CommandResponse(BaseModel):
    task_id: str
    status: str
    request: str
    accepted: bool
    engine: str = "graph"
    warnings: list[str] = Field(default_factory=list)
    result: dict[str, Any] | None = None


@router.post("/command", response_model=CommandResponse)
async def submit_command(payload: CommandRequest) -> CommandResponse:
    sanitised = sanitise_user_input(payload.text)
    if not sanitised.text:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The command was empty.")

    warnings: list[str] = []
    if sanitised.findings:
        warnings.append(
            f"Input contains instruction-like patterns ({summarise_findings(sanitised.findings)}). "
            "It will be treated as a normal request and every action still passes the policy engine."
        )

    if payload.engine == "kernel":
        from kernel.core import kernel

        if payload.wait:
            result = await kernel.execute(sanitised.text, source=payload.source)
            return CommandResponse(
                task_id=result.execution_id,
                status=result.status.value,
                request=sanitised.text,
                accepted=True,
                engine="kernel",
                warnings=warnings,
                result=result.to_dict(),
            )
        context = await kernel.submit(sanitised.text, source=payload.source)
        return CommandResponse(
            task_id=context.execution_id,
            status=context.state.value,
            request=sanitised.text,
            accepted=True,
            engine="kernel",
            warnings=warnings,
        )

    try:
        if payload.wait:
            record = await runtime.run_sync(sanitised.text, source=payload.source)
        else:
            record = await runtime.submit(sanitised.text, source=payload.source)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    return CommandResponse(
        task_id=record.task_id,
        status=record.status.value,
        request=record.request,
        accepted=True,
        engine="graph",
        warnings=warnings,
        result=record.to_dict() if payload.wait else None,
    )


class PreviewRequest(BaseModel):
    tool: str
    parameters: dict[str, Any] = Field(default_factory=dict)


@router.post("/command/preview")
async def preview_action(payload: PreviewRequest) -> dict[str, Any]:
    """Dry-run the policy engine against a single action without executing it."""
    decision = policy_engine.evaluate(payload.tool, payload.parameters)
    return decision.to_dict()


@router.get("/tools")
async def list_tools() -> dict[str, Any]:
    return {
        "count": len(registry),
        "tools": registry.catalogue(),
        "categories": sorted(registry.by_category()),
    }
