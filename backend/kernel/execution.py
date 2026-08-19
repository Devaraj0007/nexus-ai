"""The unified execution interface (section 8).

Five providers, one return shape:

    LOCAL TOOL      agent.executor.StepExecutor
    DESKTOP ACTION  agent.executor.StepExecutor  (a tool that drives the desktop)
    REMOTE TOOL     distributed.dispatch.Dispatcher
    SKILL           skills.runner.run_skill
    WORKFLOW        workflows.manager.WorkflowManager

Every one of those already exists and already owns its own execution, its own
permission prompt and its own verification. This module calls them and
normalises what comes back into `ActionResult`. It executes nothing itself --
in particular it never calls a tool's executor, because `agent.executor` is the
codebase's single path into the operating system and a second one would be a
second set of gates to keep in step.

That is the concrete meaning of "no duplicate execution engines" for this
phase: the kernel is the orchestrator above these five, not a sixth.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ai.schemas import PlanStep
from kernel.models import (
    ActionResult,
    ActionStatus,
    Artifact,
    CapabilityResolution,
    KernelError,
    KernelPlanStep,
    ProviderHandles,
    Provider,
)

log = logging.getLogger("nexus.kernel.execution")

#: How long the kernel waits for a workflow run it started. The workflow's own
#: `ResourceLimits` bound the run; this only bounds the kernel's wait so a
#: wedged run cannot hold a kernel execution open forever.
WORKFLOW_WAIT_SECONDS = 900.0
WORKFLOW_POLL_SECONDS = 0.25


def _fail(
    step: KernelPlanStep,
    resolution: CapabilityResolution,
    message: str,
    code: KernelError,
    *,
    status: ActionStatus = ActionStatus.FAILED,
) -> ActionResult:
    return ActionResult(
        status=status,
        error=message,
        error_code=code,
        provider=resolution.provider,
        capability=step.capability,
        step_id=step.id,
        policy_blocked=code is KernelError.POLICY_BLOCKED,
        permission_denied=code is KernelError.PERMISSION_DENIED,
    )


class UnifiedExecutor:
    """Dispatches one plan step to whichever provider resolved it."""

    async def run(
        self,
        step: KernelPlanStep,
        resolution: CapabilityResolution,
        *,
        execution_id: str,
        observe: bool = True,
        timeout: float | None = None,
        handles: ProviderHandles | None = None,
    ) -> ActionResult:
        handles = handles if handles is not None else ProviderHandles()
        if resolution.provider is None:
            return _fail(
                step,
                resolution,
                resolution.reason or "the capability did not resolve",
                KernelError.CAPABILITY_UNAVAILABLE,
                status=ActionStatus.BLOCKED,
            )

        try:
            if resolution.provider in {Provider.LOCAL_TOOL, Provider.DESKTOP_ACTION}:
                return await self._run_tool(
                    step, resolution, execution_id=execution_id, observe=observe
                )
            if resolution.provider is Provider.REMOTE_TOOL:
                return await self._run_remote(
                    step, resolution, execution_id=execution_id, timeout=timeout,
                    handles=handles,
                )
            if resolution.provider is Provider.SKILL:
                return await self._run_skill(
                    step, resolution, execution_id=execution_id, timeout=timeout,
                    handles=handles,
                )
            if resolution.provider is Provider.WORKFLOW:
                return await self._run_workflow(
                    step, resolution, execution_id=execution_id, handles=handles
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a provider crash is a result
            log.exception("provider %s raised for %s", resolution.provider, step.capability)
            return _fail(
                step, resolution, f"{type(exc).__name__}: {exc}"[:300],
                KernelError.EXECUTION_FAILED,
            )

        return _fail(  # pragma: no cover - Provider is closed
            step, resolution, f"provider '{resolution.provider}' cannot be executed",
            KernelError.UNSUPPORTED,
        )

    # -- local tool / desktop action ------------------------------------
    async def _run_tool(
        self,
        step: KernelPlanStep,
        resolution: CapabilityResolution,
        *,
        execution_id: str,
        observe: bool,
    ) -> ActionResult:
        """Run through `agent.executor`, which does policy, the permission
        prompt, the focus guard, the tool call, observation and verification.

        The kernel already gated this step. The executor gates it again at the
        moment of the call, and that is intentional -- see `kernel.policy`.
        """
        from agent.executor import executor as step_executor

        plan_step = PlanStep(
            tool=resolution.handle,
            parameters=dict(step.parameters),
            description=step.description or step.capability,
            expectation=step.verification or "",
            optional=step.optional,
        )
        outcome = await step_executor.run(plan_step, task_id=execution_id, observe_after=observe)

        artifacts: list[Artifact] = []
        evidence = (outcome.result or {}).get("evidence")
        if isinstance(evidence, str) and evidence:
            artifacts.append(Artifact(kind="screenshot", reference=evidence, description="evidence"))
        if outcome.observation is not None and outcome.observation.screenshot is not None:
            artifacts.append(
                Artifact(
                    kind="screenshot",
                    reference=outcome.observation.screenshot.path,
                    description="post-action observation",
                )
            )

        if outcome.policy_blocked:
            status = ActionStatus.BLOCKED
            code: KernelError | None = KernelError.POLICY_BLOCKED
        elif outcome.permission_denied:
            status = ActionStatus.BLOCKED
            code = KernelError.PERMISSION_DENIED
        elif outcome.success:
            status = ActionStatus.SUCCESS
            code = None
        else:
            status = ActionStatus.FAILED
            code = KernelError.EXECUTION_FAILED

        verification: dict[str, Any] = {}
        if outcome.verification is not None:
            verification = {
                "verdict": outcome.verification.verdict.value,
                "confidence": outcome.verification.confidence,
                "evidence": outcome.verification.evidence,
                "method": step.verification or "tool_verification",
            }

        return ActionResult(
            status=status,
            output=dict(outcome.result or {}),
            verification=verification,
            artifacts=artifacts,
            error=outcome.error or None,
            error_code=code,
            provider=resolution.provider,
            capability=step.capability,
            step_id=step.id,
            duration_ms=outcome.duration_ms,
            observation=outcome.observation.to_dict() if outcome.observation else {},
            started_at=outcome.started_at,
            finished_at=outcome.finished_at,
            policy_blocked=outcome.policy_blocked,
            permission_denied=outcome.permission_denied,
        )

    # -- remote tool ------------------------------------------------------
    async def _run_remote(
        self,
        step: KernelPlanStep,
        resolution: CapabilityResolution,
        *,
        execution_id: str,
        timeout: float | None,
        handles: ProviderHandles,
    ) -> ActionResult:
        from distributed.dispatch import dispatcher
        from distributed.models import RemoteTaskStatus

        task = await dispatcher.create(
            target_device=resolution.target,
            tool=resolution.handle,
            parameters=dict(step.parameters),
            timeout=float(timeout or 120.0),
            requested_capabilities=list(resolution.permissions),
        )
        handles.remote_task_ids.append(task.task_id)
        outcome = await dispatcher.dispatch(task)
        settled = outcome.task or task

        artifacts = [
            Artifact(kind=a.type or "remote", reference=a.reference, description=a.device_id)
            for a in settled.artifacts or []
        ]

        remote_verification = settled.verification
        verification = {
            "verdict": str(remote_verification.status).lower(),
            "evidence": remote_verification.detail,
            "method": remote_verification.method or "remote",
        }

        if settled.status is RemoteTaskStatus.COMPLETED:
            status = ActionStatus.SUCCESS
            code: KernelError | None = None
        elif settled.status is RemoteTaskStatus.CANCELLED:
            status = ActionStatus.CANCELLED
            code = KernelError.CANCELLED
        elif outcome.needs_approval:
            status = ActionStatus.BLOCKED
            code = KernelError.PERMISSION_DENIED
        else:
            status = ActionStatus.FAILED
            code = KernelError.EXECUTION_FAILED

        return ActionResult(
            status=status,
            output=dict(settled.output or {}),
            verification=verification,
            artifacts=artifacts,
            error=(settled.error or outcome.reason or None) if status is not ActionStatus.SUCCESS else None,
            error_code=code,
            provider=Provider.REMOTE_TOOL,
            capability=step.capability,
            step_id=step.id,
            permission_denied=outcome.needs_approval,
        )

    # -- skill ------------------------------------------------------------
    async def _run_skill(
        self,
        step: KernelPlanStep,
        resolution: CapabilityResolution,
        *,
        execution_id: str,
        timeout: float | None,
        handles: ProviderHandles,
    ) -> ActionResult:
        from skills.models import SkillError
        from skills.runner import run_skill

        result = await run_skill(
            resolution.handle,
            dict(step.parameters),
            parent_id=execution_id,
            timeout=timeout,
        )
        handles.skill_execution_ids.append(result.execution_id)

        if result.ok:
            status = ActionStatus.SUCCESS
            code: KernelError | None = None
        elif result.error_code is SkillError.PERMISSION_DENIED:
            status = ActionStatus.BLOCKED
            code = KernelError.PERMISSION_DENIED
        elif result.error_code is SkillError.TRUST_REFUSED:
            status = ActionStatus.BLOCKED
            code = KernelError.POLICY_BLOCKED
        elif result.error_code is SkillError.TIMEOUT:
            status = ActionStatus.TIMEOUT
            code = KernelError.RUNTIME_EXCEEDED
        elif result.error_code is SkillError.VERIFICATION_FAILED:
            status = ActionStatus.FAILED
            code = KernelError.VERIFICATION_FAILED
        else:
            status = ActionStatus.FAILED
            code = KernelError.EXECUTION_FAILED

        return ActionResult(
            status=status,
            output=dict(result.output or {}),
            verification=dict(result.verification or {}),
            artifacts=[
                Artifact(kind="output", reference=result.execution_id, description="skill output")
            ]
            if result.output
            else [],
            error="; ".join(result.errors)[:300] or None,
            error_code=code,
            provider=Provider.SKILL,
            capability=step.capability,
            step_id=step.id,
            duration_ms=result.duration_ms,
            policy_blocked=code is KernelError.POLICY_BLOCKED,
            permission_denied=code is KernelError.PERMISSION_DENIED,
        )

    # -- workflow ---------------------------------------------------------
    async def _run_workflow(
        self,
        step: KernelPlanStep,
        resolution: CapabilityResolution,
        *,
        execution_id: str,
        handles: ProviderHandles,
    ) -> ActionResult:
        """Start a workflow run and wait for it.

        The workflow engine owns the run -- its steps, its own permissions, its
        own recovery. The kernel starts it and reports what it did; it does not
        step through the workflow itself.
        """
        from workflows.manager import manager as workflow_manager
        from workflows.models import ExecutionState

        start = await workflow_manager.start(
            resolution.handle, reason=f"kernel:{execution_id}"
        )
        if not start.started:
            code = (
                KernelError.PERMISSION_DENIED
                if start.needs_permissions
                else KernelError.EXECUTION_FAILED
            )
            return _fail(
                step, resolution, start.reason or "the workflow did not start", code,
                status=ActionStatus.BLOCKED if start.needs_permissions else ActionStatus.FAILED,
            )

        run_id = start.execution.execution_id
        handles.workflow_execution_ids.append(run_id)
        execution = await self._await_workflow(workflow_manager, run_id)

        if execution is None:
            return _fail(
                step, resolution, "the workflow run disappeared while it was being watched",
                KernelError.EXECUTION_FAILED,
            )

        if execution.state is ExecutionState.COMPLETED:
            status = ActionStatus.SUCCESS
            code = None
        elif execution.state is ExecutionState.CANCELLED:
            status = ActionStatus.CANCELLED
            code = KernelError.CANCELLED
        else:
            status = ActionStatus.FAILED
            code = KernelError.EXECUTION_FAILED

        payload = execution.to_dict()
        steps = payload.get("steps", []) or []
        completed = sum(1 for s in steps if str(s.get("status", "")).lower() == "completed")

        return ActionResult(
            status=status,
            output={
                "execution_id": run_id,
                "workflow_id": resolution.handle,
                "state": execution.state.value,
                "steps": len(steps),
                "completed": completed,
            },
            verification={
                "method": "workflow_steps",
                "verdict": "pass" if status is ActionStatus.SUCCESS else "fail",
                "detail": f"{completed}/{len(steps)} workflow step(s) completed",
            },
            artifacts=[
                Artifact(kind="output", reference=run_id, description="workflow execution")
            ],
            error=(execution.error or None) if status is not ActionStatus.SUCCESS else None,
            error_code=code,
            provider=Provider.WORKFLOW,
            capability=step.capability,
            step_id=step.id,
        )

    @staticmethod
    async def _await_workflow(manager: Any, run_id: str) -> Any:
        """Poll the manager until the run settles or the kernel's wait expires.

        Polled rather than awaited on the manager's task handle: the handle is
        the manager's, and reaching into it would couple the kernel to how the
        workflow layer happens to schedule work today.
        """
        from workflows.models import ExecutionState

        waited = 0.0
        while waited < WORKFLOW_WAIT_SECONDS:
            execution = manager.execution(run_id)
            if execution is None:
                return None
            if execution.state.terminal:
                return execution
            if execution.state is ExecutionState.PAUSED:
                return execution
            await asyncio.sleep(WORKFLOW_POLL_SECONDS)
            waited += WORKFLOW_POLL_SECONDS
        return manager.execution(run_id)


unified_executor = UnifiedExecutor()
