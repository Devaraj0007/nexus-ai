"""The workflow execution engine (phase 12, steps 8, 12, 15, 16, 19–24, 41).

Runs one step at a time, checkpointing after each, exactly as the spec asks —
not as one giant function. Every action goes through `agent.executor`, so a
workflow step is indistinguishable to the policy engine, permission broker,
verifier and audit log from a step the plain runtime issued. A workflow gains no
authority by being a workflow.

Properties worth stating because they are the ones that could quietly be lost:

**Dry run never executes.** It resolves the plan, evaluates what it can observe
without acting, and reports risk. `DRY_RUN` is checked immediately before the
executor call, not only at the top, so a code path that reaches execution
without passing the gate does not exist.

**Refusals are never retried.** A policy block or denied permission ends the
step, via `recovery.diagnose`, which maps it to ABORT with no retry budget
consulted. Retrying is how a workflow would grind against the security layer
unattended, which is worse here than in an interactive task because nobody is
watching.

**Approval pauses, it does not assume.** An APPROVAL step transitions to
WAITING_FOR_APPROVAL and returns. Resuming is a separate call the user makes.

**Waits are bounded.** `intelligence.waiting` is reused; there is no `sleep`
anywhere in this module except the retry backoff, which is bounded by the
step's own retry policy.

**Parallelism is earned, not assumed.** Dependency waves say what *may* run
together; `concurrency` says what is *safe* to. Two steps with no dependency
edge can still both want the foreground window, and running those concurrently
does not make the workflow faster, it makes the keystrokes land in the wrong
application.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from agent.events import Event, bus
from workflows import recovery as recovery_module
from workflows.concurrency import ResourceKind, step_resources
from workflows.models import (
    MAX_LOOP_ITERATIONS,
    Artifact,
    Condition,
    ConditionCheck,
    ExecutionState,
    StepKind,
    StepResult,
    Workflow,
    WorkflowExecution,
    WorkflowStep,
)
from workflows.recovery import RecoveryAction
from workflows.store import executions as execution_store
from workflows.validator import execution_order, validate

log = logging.getLogger("nexus.workflows.engine")


@dataclass
class StepPlan:
    """What a dry run reports for one step (step 12)."""

    step_id: str
    description: str
    action: str
    risk: str
    verification: str
    permissions: list[str] = field(default_factory=list)
    would_skip: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "description": self.description,
            "action": self.action,
            "risk": self.risk,
            "verification": self.verification,
            "permissions": self.permissions,
            "would_skip": self.would_skip,
        }


async def evaluate_condition(condition: Condition, execution: WorkflowExecution) -> tuple[bool, str]:
    """Evaluate one condition against the real machine (step 8).

    A closed set of checks, each reading the existing observation layer. There
    is no expression evaluation anywhere in here — that is the whole reason
    `ConditionCheck` is an enum.
    """
    check = condition.check
    subject = condition.subject

    result = False
    detail = ""

    try:
        if check in {ConditionCheck.APPLICATION_RUNNING, ConditionCheck.APPLICATION_NOT_RUNNING}:
            from agent.world_state import world

            state = await world.snapshot()
            running = state.is_process_running(subject) or state.window_for(subject) is not None
            result = running if check is ConditionCheck.APPLICATION_RUNNING else not running
            detail = f"{subject} is {'running' if running else 'not running'}"

        elif check is ConditionCheck.WINDOW_EXISTS:
            from agent.world_state import world

            state = await world.snapshot()
            result = state.window_for(subject) is not None
            detail = f"window matching '{subject}' {'found' if result else 'not found'}"

        elif check in {ConditionCheck.FILE_EXISTS, ConditionCheck.FILE_NOT_EXISTS}:
            # Reuse the filesystem layer's confinement rather than touching the
            # path directly: a condition must not be able to probe somewhere a
            # read could not go.
            from automation.filesystem import assert_readable
            from pathlib import Path

            exists = False
            try:
                exists = assert_readable(Path(subject).expanduser()).is_file()
            except Exception as exc:  # noqa: BLE001 - refused or absent both mean "no"
                detail = f"cannot see {subject}: {str(exc)[:80]}"
            result = exists if check is ConditionCheck.FILE_EXISTS else not exists
            detail = detail or f"{subject} {'exists' if exists else 'does not exist'}"

        elif check in {
            ConditionCheck.PREVIOUS_STEP_SUCCEEDED,
            ConditionCheck.PREVIOUS_STEP_FAILED,
        }:
            prior = next(
                (r for r in execution.completed_steps if r.step_id == subject), None
            )
            if prior is None:
                result = False
                detail = f"step '{subject}' has not run"
            else:
                succeeded = prior.success and not prior.skipped
                result = succeeded if check is ConditionCheck.PREVIOUS_STEP_SUCCEEDED else not succeeded
                detail = f"step '{subject}' {'succeeded' if succeeded else 'did not succeed'}"

        elif check is ConditionCheck.NETWORK_AVAILABLE:
            import socket

            try:
                await asyncio.to_thread(
                    lambda: socket.create_connection(("1.1.1.1", 53), timeout=2).close()
                )
                result = True
            except OSError:
                result = False
            detail = f"network {'available' if result else 'unavailable'}"

    except Exception as exc:  # noqa: BLE001 - an unevaluable condition is False, not a crash
        log.debug("condition %s failed to evaluate: %s", check.value, exc)
        return False, f"could not evaluate {check.value}: {str(exc)[:80]}"

    if condition.negate:
        result = not result
        detail = f"not ({detail})"
    return result, detail


def parallel_batches(
    steps: list[WorkflowStep], *, max_parallel: int
) -> list[list[WorkflowStep]]:
    """Split one dependency wave into batches that are safe to run together.

    A wave means "no declared dependency between these". That is necessary for
    concurrency and nowhere near sufficient: `open_application` for Chrome and
    for VS Code have no edge between them, and both want the foreground.

    The rule is that within a batch no two steps may claim the same exclusive
    resource. Anything exclusive gets a batch to itself; the genuinely
    independent remainder runs together up to `max_parallel`.
    """
    batches: list[list[WorkflowStep]] = []
    current: list[WorkflowStep] = []
    claimed: set[tuple[str, str]] = set()

    for step in steps:
        exclusive = {
            (r.kind.value, r.identifier)
            for r in step_resources(step)
            if r.kind in {ResourceKind.DESKTOP, ResourceKind.BROWSER} or r.write
        }

        conflicts = bool(exclusive & claimed)
        if conflicts or len(current) >= max(1, max_parallel):
            if current:
                batches.append(current)
            current, claimed = [step], set(exclusive)
        else:
            current.append(step)
            claimed |= exclusive

    if current:
        batches.append(current)
    return batches


async def resolve_loop_items(step: WorkflowStep, execution: WorkflowExecution) -> list[str]:
    """What a LOOP step iterates over (step 23).

    Two sources, both closed: a named filesystem location resolved through the
    filesystem layer's own confinement, or a list already in the execution
    context put there by an earlier step. There is no third source, and neither
    is a pattern that gets evaluated.

    The result is truncated to the step's iteration limit *here*, so nothing
    downstream has to remember to bound it.
    """
    ceiling = max(1, min(step.max_iterations, MAX_LOOP_ITERATIONS))
    source = (step.loop_over or "").strip()
    if not source:
        return []

    if source.startswith("context:"):
        key = source[len("context:"):].strip()
        raw = execution.context.get(key)
        if not isinstance(raw, (list, tuple)):
            return []
        return [str(x) for x in raw][:ceiling]

    try:
        from automation.filesystem import named_location

        directory = await asyncio.to_thread(named_location, source.split("/")[0])
        remainder = source.partition("/")[2].strip("/")
        target = (directory / remainder) if remainder else directory
        # Confinement re-checked after joining: a `loop_over` of
        # "downloads/../../Windows" must not escape.
        target.resolve().relative_to(directory)
        entries = await asyncio.to_thread(
            lambda: sorted(str(p) for p in target.iterdir() if p.is_file())
        )
        return entries[:ceiling]
    except Exception as exc:  # noqa: BLE001 - an unreadable source iterates zero times
        log.warning("loop source '%s' could not be read: %s", source, exc)
        return []


def _artifacts_from(step: WorkflowStep, outcome: Any) -> list[Artifact]:
    """Anything the step produced that is worth keeping (step 24)."""
    found: list[Artifact] = []
    result = getattr(outcome, "result", None) or {}
    data = result.get("data") if isinstance(result, dict) else None
    data = data if isinstance(data, dict) else {}

    evidence = result.get("evidence") if isinstance(result, dict) else None
    if evidence:
        found.append(Artifact(type="screenshot", value=str(evidence), created_by_step=step.step_id))

    for key in ("path", "destination", "file", "folder"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            found.append(Artifact(type="file", value=value, created_by_step=step.step_id))
            break

    for key in ("url", "final_url"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            found.append(Artifact(type="url", value=value, created_by_step=step.step_id))
            break

    results = data.get("results")
    if isinstance(results, list) and results:
        found.append(
            Artifact(
                type="data",
                value=f"{len(results)} results extracted",
                created_by_step=step.step_id,
            )
        )

    return found


def _is_remote(step: WorkflowStep) -> bool:
    """Whether this step names a device other than the one we are running on.

    A step targeting *this* machine's own device id is not remote — it would
    otherwise take a network round trip to reach the executor sitting in the
    same process, which is slower and no safer.
    """
    target = (step.target_device or "").strip()
    if not target:
        return False
    try:
        from distributed.identity import local

        return target != local.device_id
    except Exception:  # noqa: BLE001 - if distribution cannot load, nothing is remote
        return False


class WorkflowEngine:
    """Executes one workflow run, step by step, checkpointing as it goes."""

    async def dry_run(self, workflow: Workflow) -> dict[str, Any]:
        """Report what would happen. Executes nothing (step 12)."""
        report = validate(workflow)
        waves = execution_order(workflow)
        limits = workflow.limits.clamped()

        plans: list[StepPlan] = []
        for step in workflow.steps:
            plans.append(
                StepPlan(
                    step_id=step.step_id,
                    description=step.description or step.action,
                    action=step.action or step.kind.value,
                    risk=step.risk.value,
                    verification=step.verification.method,
                    permissions=[p.value for p in step.permissions],
                )
            )

        batches: list[list[str]] = []
        for wave in waves:
            members = [step for sid in wave if (step := workflow.step(sid)) is not None]
            for batch in parallel_batches(members, max_parallel=limits.max_parallel):
                batches.append([s.step_id for s in batch])

        return {
            "workflow_id": workflow.workflow_id,
            "name": workflow.name,
            "valid": report.valid,
            "validation": report.to_dict(),
            "risk": workflow.risk.value,
            "required_permissions": [p.value for p in workflow.required_permissions],
            "unapproved_permissions": [p.value for p in workflow.unapproved_permissions],
            "waves": waves,
            "parallel_batches": batches,
            "steps": [p.to_dict() for p in plans],
            "executed": False,
        }

    def start(
        self,
        workflow: Workflow,
        *,
        triggered_by: str = "manual",
        dry_run: bool = False,
    ) -> tuple[WorkflowExecution | None, str]:
        """Create a run, or refuse with a reason."""
        report = validate(workflow)
        execution = WorkflowExecution(
            workflow_id=workflow.workflow_id,
            workflow_version=workflow.version,
            triggered_by=triggered_by,
            dry_run=dry_run,
        )
        execution.transition(ExecutionState.VALIDATING)

        if not report.valid:
            execution.error = f"workflow is invalid: {report.summary()}"
            execution.transition(ExecutionState.FAILED)
            execution_store.finish(execution)
            return execution, execution.error

        # Permissions are the user's to grant, not the engine's to assume.
        if workflow.unapproved_permissions and not dry_run:
            execution.error = (
                "needs permission: "
                + ", ".join(p.value for p in workflow.unapproved_permissions)
            )
            # A refused transition is a bug, not something to shrug off: it
            # would leave the run claiming a state it is not in. Fail closed.
            moved, reason = execution.transition(ExecutionState.WAITING_FOR_PERMISSION)
            if not moved:
                log.error("could not park %s for permission: %s", execution.execution_id, reason)
                execution.transition(ExecutionState.FAILED)
                execution_store.finish(execution)
                return execution, f"{execution.error} ({reason})"
            execution_store.save(execution)
            return execution, execution.error

        execution.transition(ExecutionState.READY)
        execution_store.save(execution)
        return execution, ""

    async def run(
        self,
        workflow: Workflow,
        execution: WorkflowExecution,
        *,
        cancelled: Any = None,
    ) -> WorkflowExecution:
        """Drive a run to a terminal or waiting state.

        `cancelled` is an optional zero-argument callable checked between steps,
        so a cancel takes effect at a step boundary rather than mid-gesture.
        """
        started = time.perf_counter()
        limits = workflow.limits.clamped()

        if execution.state in {ExecutionState.READY, ExecutionState.PAUSED}:
            execution.transition(ExecutionState.RUNNING)
        elif execution.state is not ExecutionState.RUNNING:
            return execution

        await bus.emit(
            Event.WORKFLOW_STARTED,
            task_id=execution.execution_id,
            message=f"{workflow.name} started",
            workflow_id=workflow.workflow_id,
            execution_id=execution.execution_id,
            dry_run=execution.dry_run,
            triggered_by=execution.triggered_by,
        )

        waves = execution_order(workflow)
        if not waves:
            execution.error = "the workflow's steps cannot be ordered"
            return await self._fail(workflow, execution)

        # Body steps of a loop are driven by the loop, not by the wave walk.
        loop_bodies = {
            body_id
            for step in workflow.steps
            if step.kind is StepKind.LOOP
            for body_id in (s.step_id for s in workflow.steps if step.step_id in s.depends_on)
        }

        for wave in waves:
            pending = [
                step
                for sid in wave
                if (step := workflow.step(sid)) is not None
                and sid not in execution.completed_ids
                and sid not in loop_bodies
            ]

            for batch in parallel_batches(pending, max_parallel=limits.max_parallel):
                if cancelled is not None and cancelled():
                    execution.error = "cancelled by the operator"
                    return await self._cancel(workflow, execution)

                # Someone paused or parked this run from outside — `manager.pause`
                # moves the state and expects the loop to notice. Checking only
                # the `cancelled` callable let a paused run keep executing every
                # remaining step, which is the opposite of what pause means.
                if execution.state is not ExecutionState.RUNNING:
                    execution_store.save(execution)
                    return execution

                if time.perf_counter() - started > limits.max_runtime_seconds:
                    execution.error = (
                        f"exceeded the {limits.max_runtime_seconds:.0f}s runtime limit"
                    )
                    return await self._fail(workflow, execution)

                if len(batch) == 1:
                    outcomes = [await self._run_step(batch[0], workflow, execution)]
                else:
                    # Genuinely independent steps, confirmed by `parallel_batches`
                    # against declared resources rather than by hopefulness.
                    outcomes = list(
                        await asyncio.gather(
                            *(self._run_step(s, workflow, execution) for s in batch)
                        )
                    )

                for step, outcome in zip(batch, outcomes):
                    if outcome is None:  # the run is now waiting; stop here
                        execution_store.save(execution)
                        return execution

                    execution.record(outcome)
                    execution_store.save(execution)  # checkpoint after every step

                    if not outcome.success and not outcome.skipped and not step.optional:
                        execution.error = outcome.error or f"step '{step.step_id}' failed"
                        return await self._fail(workflow, execution)

        execution.current_step = ""
        execution.transition(ExecutionState.COMPLETED)
        execution_store.finish(execution)
        await bus.emit(
            Event.WORKFLOW_COMPLETED,
            task_id=execution.execution_id,
            message=f"{workflow.name} completed",
            workflow_id=workflow.workflow_id,
            execution_id=execution.execution_id,
            steps=len(execution.completed_steps),
            artifacts=len(execution.artifacts),
        )
        return execution

    # -- terminal transitions -------------------------------------------

    async def _fail(self, workflow: Workflow, execution: WorkflowExecution) -> WorkflowExecution:
        execution.transition(ExecutionState.FAILED)
        execution_store.finish(execution)
        await bus.emit(
            Event.WORKFLOW_FAILED,
            task_id=execution.execution_id,
            message=execution.error,
            workflow_id=workflow.workflow_id,
            execution_id=execution.execution_id,
        )
        return execution

    async def _cancel(self, workflow: Workflow, execution: WorkflowExecution) -> WorkflowExecution:
        execution.transition(ExecutionState.CANCELLED)
        execution_store.finish(execution)
        await bus.emit(
            Event.WORKFLOW_CANCELLED,
            task_id=execution.execution_id,
            message=execution.error or "cancelled",
            workflow_id=workflow.workflow_id,
            execution_id=execution.execution_id,
        )
        return execution

    # -- one step --------------------------------------------------------

    async def _run_step(
        self, step: WorkflowStep, workflow: Workflow, execution: WorkflowExecution
    ) -> StepResult | None:
        """Run one step. Returns None when the run must stop and wait."""
        started = time.perf_counter()
        execution.current_step = step.step_id

        await bus.emit(
            Event.WORKFLOW_STEP_STARTED,
            task_id=execution.execution_id,
            message=step.description or step.action or step.kind.value,
            workflow_id=workflow.workflow_id,
            execution_id=execution.execution_id,
            step_id=step.step_id,
            risk=step.risk.value,
        )

        # Preconditions first: a step whose conditions do not hold is skipped,
        # which is a normal outcome, not a failure.
        for condition in step.preconditions:
            holds, detail = await evaluate_condition(condition, execution)
            if not holds:
                return await self._finish_step(
                    workflow,
                    execution,
                    StepResult(
                        step_id=step.step_id,
                        success=True,
                        skipped=True,
                        message=f"skipped: {detail}",
                        verification="skipped",
                        duration_ms=int((time.perf_counter() - started) * 1000),
                    ),
                )

        if step.kind is StepKind.APPROVAL:
            execution.pending_approval = step.approval_prompt or "Approve this step?"
            execution.transition(ExecutionState.WAITING_FOR_APPROVAL)
            await bus.emit(
                Event.WORKFLOW_APPROVAL_REQUIRED,
                task_id=execution.execution_id,
                message=execution.pending_approval,
                workflow_id=workflow.workflow_id,
                execution_id=execution.execution_id,
                step_id=step.step_id,
            )
            from workflows.notifications import NotificationKind, notifications

            await notifications.notify(
                NotificationKind.APPROVAL_REQUIRED,
                title=f"{workflow.name} needs approval",
                message=execution.pending_approval,
                workflow_id=workflow.workflow_id,
                execution_id=execution.execution_id,
            )
            return None

        if step.kind is StepKind.LOOP:
            return await self._run_loop(step, workflow, execution, started)

        if step.kind is StepKind.WAIT:
            from intelligence.waiting import wait_until, window_exists

            target = str(step.parameters.get("window", "")) or step.description
            result = await wait_until(
                window_exists(target), timeout=step.timeout, description=f"window '{target}'"
            )
            return await self._finish_step(
                workflow,
                execution,
                StepResult(
                    step_id=step.step_id,
                    success=result.ok,
                    message=result.detail,
                    error="" if result.ok else result.detail,
                    verification="pass" if result.ok else "fail",
                    duration_ms=result.waited_ms,
                ),
            )

        # Phase 14: a step naming another device is dispatched rather than
        # executed. It is checked here, before the kind branches, so an ACTION
        # and a SKILL step reach the remote path the same way and neither can
        # fall through to local execution by accident.
        if _is_remote(step):
            return await self._finish_step(
                workflow, execution, await self._run_remote_step(step, workflow, execution, started)
            )

        if step.kind is StepKind.SKILL:
            return await self._finish_step(
                workflow, execution, await self._run_skill_step(step, execution, started)
            )

        if step.kind is not StepKind.ACTION:
            # CONDITION / PARALLEL / VERIFICATION nodes carry no action of their
            # own; they are structural and pass through.
            return await self._finish_step(
                workflow,
                execution,
                StepResult(
                    step_id=step.step_id,
                    success=True,
                    skipped=True,
                    message=f"{step.kind.value} node",
                    verification="skipped",
                ),
            )

        return await self._finish_step(
            workflow, execution, await self._execute_action(step, workflow, execution, started)
        )

    async def _execute_action(
        self,
        step: WorkflowStep,
        workflow: Workflow,
        execution: WorkflowExecution,
        started: float,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> StepResult:
        """Run an ACTION step through the shared executor, with recovery."""
        # Dry run is gated here, immediately before the executor, so there is no
        # path that reaches execution without passing this check.
        if execution.dry_run:
            return StepResult(
                step_id=step.step_id,
                success=True,
                skipped=True,
                message=f"dry run: would call {step.action} ({step.risk.value} risk)",
                verification="skipped",
            )

        from agent.executor import executor
        from ai.schemas import PlanStep

        parameters = dict(step.parameters)
        if overrides:
            parameters.update(overrides)

        plan_step = PlanStep(
            tool=step.action,
            parameters=parameters,
            description=step.description,
            expectation="; ".join(step.postconditions),
            optional=step.optional,
        )

        max_attempts = max(1, min(step.retry.max_attempts, workflow.limits.clamped().max_retries))
        last_error = ""
        diagnosis = None

        for attempt in range(1, max_attempts + 1):
            outcome = await executor.run(plan_step, task_id=execution.execution_id)

            if outcome.success:
                verdict = "unknown"
                if outcome.verification is not None:
                    verdict = outcome.verification.verdict.value

                for artifact in _artifacts_from(step, outcome):
                    execution.add_artifact(artifact, limit=workflow.limits.clamped().max_artifacts)

                return StepResult(
                    step_id=step.step_id,
                    success=True,
                    attempts=attempt,
                    message=str(outcome.result.get("message", "")),
                    verification=verdict,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )

            last_error = outcome.error or "the step failed"

            diagnosis = recovery_module.diagnose(
                error=last_error,
                attempt=attempt,
                max_attempts=max_attempts,
                optional=step.optional,
                policy_blocked=outcome.policy_blocked,
                permission_denied=outcome.permission_denied,
                hijacked=outcome.hijacked,
            )

            if diagnosis.action in {RecoveryAction.ABORT, RecoveryAction.PAUSE,
                                    RecoveryAction.CONTINUE}:
                break

            await bus.emit(
                Event.WORKFLOW_RECOVERY_STARTED,
                task_id=execution.execution_id,
                message=diagnosis.reason,
                workflow_id=workflow.workflow_id,
                execution_id=execution.execution_id,
                step_id=step.step_id,
                diagnosis=diagnosis.to_dict(),
            )

            if diagnosis.action is RecoveryAction.REOBSERVE_AND_RETRY:
                observed = await recovery_module.reobserve()
                log.info("re-observed before retrying '%s': %s", step.step_id, observed)

            # Bounded, and only on a class we already decided is safe to retry.
            backoff = max(0.0, min(step.retry.backoff_seconds * attempt, 10.0))
            if backoff:
                await asyncio.sleep(backoff)

        # `CONTINUE` means the step is optional and the run goes on without it.
        if diagnosis is not None and diagnosis.action is RecoveryAction.CONTINUE:
            return StepResult(
                step_id=step.step_id,
                success=True,
                skipped=True,
                attempts=max_attempts,
                message=f"optional step failed and was skipped: {last_error}",
                verification="skipped",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        return StepResult(
            step_id=step.step_id,
            success=False,
            attempts=max_attempts,
            error=(
                f"{last_error} ({diagnosis.reason})" if diagnosis is not None else last_error
            )[:300],
            verification="fail",
            duration_ms=int((time.perf_counter() - started) * 1000),
        )

    async def _run_skill_step(
        self, step: WorkflowStep, execution: WorkflowExecution, started: float
    ) -> StepResult:
        """Invoke a skill from a workflow (phase 13, step 14).

        The skill runs through `skills.run_skill`, which re-applies its own
        pre-flight — enabled, valid, dependencies, permissions, limits. A
        workflow does not get to skip those, so disabling a skill blocks every
        workflow that calls it without needing to touch the workflows.

        Its structured output is placed in the execution context under the step
        id, which is how a later step or another skill composes with it.
        """
        if execution.dry_run:
            return StepResult(
                step_id=step.step_id,
                success=True,
                skipped=True,
                message=f"dry run: would invoke skill '{step.action}'",
                verification="skipped",
            )

        from skills.runner import run_skill

        result = await run_skill(
            step.action,
            dict(step.parameters),
            parent_id=execution.execution_id,
            timeout=step.timeout,
        )

        # Structured output, available to later steps by step id.
        execution.context[f"skill_{step.step_id}"] = result.output

        for key in ("path", "url", "report"):
            value = result.output.get(key)
            if isinstance(value, str) and value.strip():
                execution.add_artifact(
                    Artifact(
                        type="file" if key == "path" else ("url" if key == "url" else "report"),
                        value=value,
                        created_by_step=step.step_id,
                    )
                )
                break

        verdict = str(result.verification.get("verdict", "unknown"))
        return StepResult(
            step_id=step.step_id,
            success=result.ok,
            attempts=1,
            message=f"{step.action}: {result.verification.get('detail', '')}"[:300],
            error="; ".join(result.errors)[:300],
            verification=verdict if verdict in {"pass", "fail", "uncertain"} else "unknown",
            duration_ms=int((time.perf_counter() - started) * 1000),
        )

    async def _run_remote_step(
        self,
        step: WorkflowStep,
        workflow: Workflow,
        execution: WorkflowExecution,
        started: float,
    ) -> StepResult:
        """Run one step on another device (phase 14, step 14).

        The engine is not duplicated and no second engine exists: dependency
        ordering, waves, checkpointing, recovery and artifacts are all the ones
        above. The only thing that changes is *where* the work happens, and that
        goes through `distributed.dispatch`, which re-runs the whole trust,
        capability, permission and approval pre-flight for every step.

        The workflow layer of the permission conjunction (step 19) is applied
        here: a distributed step cannot carry a permission its workflow was
        never granted, whatever the target device would otherwise allow.
        """
        if execution.dry_run:
            return StepResult(
                step_id=step.step_id,
                success=True,
                skipped=True,
                message=(
                    f"dry run: would run {step.action} on device '{step.target_device}'"
                ),
                verification="skipped",
            )

        from distributed.dispatch import dispatcher
        from distributed.models import ResourceRef
        from distributed.permissions import evaluate_workflow_step

        granted = evaluate_workflow_step(workflow, step)
        if not granted.allowed:
            return StepResult(
                step_id=step.step_id,
                success=False,
                attempts=1,
                error=granted.reason[:300],
                verification="fail",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        is_skill = step.kind is StepKind.SKILL
        task = await dispatcher.create(
            target_device=step.target_device,
            tool="" if is_skill else step.action,
            skill_id=step.action if is_skill else "",
            parameters=dict(step.parameters),
            resources={
                name: ResourceRef.from_dict(ref)
                for name, ref in (step.device_resources or {}).items()
            },
            timeout=step.timeout,
            workflow_id=workflow.workflow_id,
            workflow_execution_id=execution.execution_id,
            workflow_step_id=step.step_id,
        )

        outcome = await dispatcher.dispatch(task)
        remote = outcome.task or task

        # Structured output, available to later steps by step id — the same
        # contract a local skill step already offers, so a workflow composes
        # across machines without its steps knowing which ran where (step 15).
        execution.context[f"remote_{step.step_id}"] = {
            "device": step.target_device,
            "status": remote.status.value,
            "output": remote.output,
            "verification": remote.verification.to_dict(),
        }

        for artifact in remote.artifacts:
            execution.add_artifact(
                Artifact(
                    type=artifact.type,
                    # Device-scoped: the same file name on two machines is two
                    # different files, and a bare name would lose that.
                    value=f"{artifact.device_id}:{artifact.reference}",
                    created_by_step=step.step_id,
                )
            )

        from distributed.models import RemoteTaskStatus

        if remote.status is RemoteTaskStatus.COMPLETED:
            verdict = {"PASS": "pass", "FAIL": "fail", "UNCERTAIN": "uncertain"}.get(
                remote.verification.status, "unknown"
            )
            return StepResult(
                step_id=step.step_id,
                success=True,
                attempts=remote.attempts or 1,
                message=f"{step.action} ran on '{step.target_device}'",
                verification=verdict,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        # A parked task is a failure *of this step* — the run cannot continue
        # past a dependency whose outcome is unknown — but the task itself stays
        # WAITING_FOR_DEVICE and resumable, rather than being cancelled here.
        return StepResult(
            step_id=step.step_id,
            success=False,
            attempts=remote.attempts or 1,
            error=(
                f"{step.action} on '{step.target_device}': "
                f"{remote.error or outcome.reason or remote.status.value}"
            )[:300],
            verification="fail" if remote.verification.status == "FAIL" else "unknown",
            duration_ms=int((time.perf_counter() - started) * 1000),
        )

    async def _run_loop(
        self,
        step: WorkflowStep,
        workflow: Workflow,
        execution: WorkflowExecution,
        started: float,
    ) -> StepResult:
        """Iterate the loop body over a bounded item list (step 23).

        The body is every step declaring a dependency on this loop. Each
        iteration injects the current item into the body step's
        `item_parameter` by assignment. There is no template, no interpolation
        and no expression — the item is a value being placed into a named
        parameter that the tool's own schema will then validate.
        """
        items = await resolve_loop_items(step, execution)
        body = [s for s in workflow.steps if step.step_id in s.depends_on]

        if not items:
            return StepResult(
                step_id=step.step_id,
                success=True,
                skipped=True,
                message=f"loop over '{step.loop_over}' had nothing to iterate",
                verification="skipped",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        completed = 0
        failures: list[str] = []

        for index, item in enumerate(items, start=1):
            if time.perf_counter() - started > workflow.limits.clamped().max_runtime_seconds:
                failures.append(f"stopped at item {index}: the runtime limit was reached")
                break

            for body_step in body:
                if body_step.kind is not StepKind.ACTION:
                    continue
                outcome = await self._execute_action(
                    body_step,
                    workflow,
                    execution,
                    time.perf_counter(),
                    overrides={body_step.item_parameter: item},
                )
                if not outcome.success and not outcome.skipped and not body_step.optional:
                    failures.append(f"item {index} ({body_step.step_id}): {outcome.error}")
                    break
            else:
                completed += 1
                continue
            break  # a body failure stops the loop rather than grinding on

        execution.context[f"loop_{step.step_id}"] = {
            "items": len(items),
            "completed": completed,
            "failures": failures[:5],
        }

        success = not failures
        return StepResult(
            step_id=step.step_id,
            success=success,
            attempts=1,
            message=f"{completed} of {len(items)} item(s) processed",
            error="; ".join(failures)[:300],
            verification="pass" if success else "fail",
            duration_ms=int((time.perf_counter() - started) * 1000),
        )

    async def _finish_step(
        self, workflow: Workflow, execution: WorkflowExecution, result: StepResult
    ) -> StepResult:
        # The result goes in as one nested value rather than splatted: it has
        # its own `message` key, and splatting it collided with the bus's.
        await bus.emit(
            Event.WORKFLOW_STEP_COMPLETED if result.success else Event.WORKFLOW_STEP_FAILED,
            task_id=execution.execution_id,
            message=result.message or result.error,
            workflow_id=workflow.workflow_id,
            execution_id=execution.execution_id,
            step_id=result.step_id,
            result=result.to_dict(),
        )
        return result

    # -- user control ----------------------------------------------------

    async def approve(self, execution: WorkflowExecution, approved: bool) -> tuple[bool, str]:
        """Answer a pending approval (step 15)."""
        if execution.state is not ExecutionState.WAITING_FOR_APPROVAL:
            return False, "this run is not waiting for approval"

        step_id = execution.current_step
        execution.pending_approval = ""

        if not approved:
            execution.record(
                StepResult(step_id=step_id, success=False, error="approval denied by the user",
                           verification="fail")
            )
            execution.error = "approval denied"
            execution.transition(ExecutionState.FAILED)
            execution_store.finish(execution)
            await bus.emit(
                Event.WORKFLOW_FAILED,
                task_id=execution.execution_id,
                message="approval denied",
                workflow_id=execution.workflow_id,
                execution_id=execution.execution_id,
            )
            return True, "denied"

        execution.record(
            StepResult(step_id=step_id, success=True, message="approved by the user",
                       verification="pass")
        )
        execution.transition(ExecutionState.RUNNING)
        execution_store.save(execution)
        return True, "approved"

    async def cancel(self, execution: WorkflowExecution) -> bool:
        ok, _ = execution.transition(ExecutionState.CANCELLED)
        if ok:
            execution.error = execution.error or "cancelled by the operator"
            execution_store.finish(execution)
            await bus.emit(
                Event.WORKFLOW_CANCELLED,
                task_id=execution.execution_id,
                message=execution.error,
                workflow_id=execution.workflow_id,
                execution_id=execution.execution_id,
            )
        return ok

    async def pause(self, execution: WorkflowExecution) -> bool:
        ok, _ = execution.transition(ExecutionState.PAUSED)
        if ok:
            execution_store.save(execution)
            await bus.emit(
                Event.WORKFLOW_PAUSED,
                task_id=execution.execution_id,
                message="paused",
                workflow_id=execution.workflow_id,
                execution_id=execution.execution_id,
            )
        return ok


engine = WorkflowEngine()
