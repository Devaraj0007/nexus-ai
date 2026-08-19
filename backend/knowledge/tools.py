"""Knowledge tools (phase 18).

Three, and the risk floors are the interesting part.

`recall_context` and `application_intelligence` are observation: they read what
is already stored and return it. `start_environment` opens applications, so it
is `MODERATE` — and it does not open them itself. It asks the kernel to, once
per application, which is where the policy gate and the permission prompt live.

There is deliberately no `remember` tool. Writing to the operator's personal
context is something the operator does, through the API or the UI; giving the
planner a tool for it would let a model decide what Nexus believes about the
person using it.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from automation.registry import ToolResult, registry, timed
from security.risk_classifier import RiskLevel


class RecallParams(BaseModel):
    request: str = Field(min_length=1, max_length=300, description="What the task is about")
    application: str = Field(default="", max_length=120, description="Application in play")


@registry.register(
    "recall_context",
    description="Retrieve the approved personal, application and project context for a task",
    params_model=RecallParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='recall_context({"request": "start my dev environment"})',
)
async def _recall_context(params: RecallParams) -> ToolResult:
    async def run() -> ToolResult:
        from knowledge.retrieval import build

        context = await build(params.request, application=params.application)
        payload: dict[str, Any] = context.to_dict()
        if not context.used:
            return ToolResult(
                success=True,
                message="nothing relevant is stored for this task",
                data=payload,
            )
        return ToolResult(
            success=True,
            message=(
                f"{len(context.personal)} approved record(s), "
                f"{len(context.knowledge_hits)} knowledge hit(s), "
                f"{len(context.withheld)} withheld"
            ),
            data=payload,
        )

    return await timed(run)


class ApplicationParams(BaseModel):
    application: str = Field(min_length=1, max_length=120)


@registry.register(
    "application_intelligence",
    description="What Nexus knows about driving one application, and where each part came from",
    params_model=ApplicationParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='application_intelligence({"application": "chrome"})',
)
async def _application_intelligence(params: ApplicationParams) -> ToolResult:
    async def run() -> ToolResult:
        from knowledge.applications import intelligence

        view = intelligence(params.application, check_installed=True)
        return ToolResult(
            success=True,
            message=(
                f"{view.display}: "
                + ("measured knowledge" if view.known else "no measured knowledge yet")
            ),
            data=view.to_dict(),
        )

    return await timed(run)


class EnvironmentParams(BaseModel):
    environment: str = Field(min_length=1, max_length=40, description="Environment id")


@registry.register(
    "start_environment",
    description="Open the applications of an approved environment, through the kernel",
    params_model=EnvironmentParams,
    #: Opens applications. Each launch is separately gated by the kernel; this
    #: floor is about the tool itself, not a substitute for that.
    permission_level=RiskLevel.MODERATE,
    category="applications",
    example='start_environment({"environment": "development"})',
)
async def _start_environment(params: EnvironmentParams) -> ToolResult:
    async def run() -> ToolResult:
        from knowledge.environments import start

        outcome = await start(params.environment)
        if not outcome.get("started") and not outcome.get("partial"):
            return ToolResult.fail(
                str(outcome.get("reason") or "the environment could not be started"),
                **outcome,
            )
        opened = outcome.get("opened", [])
        failed = outcome.get("failed", [])
        message = f"opened {', '.join(opened)}" if opened else "nothing opened"
        if failed:
            message += f"; failed: {', '.join(f['application'] for f in failed)}"
        return ToolResult(
            success=not failed,
            message=message,
            error=None if not failed else message,
            data=outcome,
        )

    return await timed(run)
