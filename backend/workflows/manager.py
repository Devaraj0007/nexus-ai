"""Workflow lifecycle orchestration (phase 12, steps 13, 28, 30, 32, 40, 41).

The engine runs one workflow. This decides *whether* it may, keeps track of the
ones in flight, and owns everything that has to happen around a run: conflict
checks, permission grants, trigger and schedule registration, events, telemetry
and notifications.

Splitting it this way is the point. `engine.run` is a function of a workflow and
an execution; it has no opinion about what else is happening on the machine.
The policy — that two runs cannot both drive the desktop, that a workflow needs
its permissions granted before it is enabled rather than mid-run at 3am, that a
trigger firing is a request and not an execution — lives here, in one readable
place, instead of being distributed through the engine as special cases.

Restart behaviour, which is where automation systems usually get this wrong:

* Interrupted runs are marked PAUSED and **never resumed automatically**. The
  desktop has moved on; replaying into it is precisely the wrong thing.
* Schedules are reloaded, and occurrences missed while the process was down are
  skipped and reported rather than fired in a burst on startup.
* Enabled workflows re-register their triggers, because a trigger that silently
  stopped working after a reboot is worse than one that never worked.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from agent.events import Event, bus
from workflows.concurrency import Disposition, check as check_conflicts
from workflows.engine import engine
from workflows.models import (
    ExecutionState,
    Permission,
    Workflow,
    WorkflowExecution,
    WorkflowStatus,
)
from workflows.notifications import NotificationKind, notifications
from workflows.scheduler import scheduler
from workflows.store import executions as execution_store
from workflows.store import workflows as workflow_store
from workflows.toolmap import apply_contract
from workflows.triggers import TriggerEvent, router
from workflows.validator import validate

log = logging.getLogger("nexus.workflows.manager")

#: Ceiling on simultaneous runs, independent of whether they conflict. Even
#: non-conflicting workflows compete for CPU and for the observation layer.
MAX_CONCURRENT_RUNS = 3


@dataclass
class ActiveRun:
    execution: WorkflowExecution
    workflow: Workflow
    task: asyncio.Task[Any] | None = None
    cancelled: bool = False
    #: What asked for this run: "manual", "scheduled (09:00)", a trigger reason.
    reason: str = "manual"

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.execution.to_dict(),
            "workflow_name": self.workflow.name,
            "reason": self.reason,
            "total_steps": len(self.workflow.steps),
        }


@dataclass
class StartResult:
    """What happened when a run was requested. A refusal is a result, not an error."""

    started: bool
    execution: WorkflowExecution | None = None
    reason: str = ""
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    needs_permissions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "started": self.started,
            "execution": self.execution.to_dict() if self.execution else None,
            "execution_id": self.execution.execution_id if self.execution else "",
            "reason": self.reason,
            "conflicts": self.conflicts,
            "needs_permissions": self.needs_permissions,
        }


class WorkflowManager:
    """The one object the API and the triggers talk to."""

    def __init__(self) -> None:
        self._active: dict[str, ActiveRun] = {}
        self._lock = asyncio.Lock()

    # ---- definitions --------------------------------------------------

    def _prepare(self, workflow: Workflow) -> Workflow:
        """Derive every safety field before the definition is trusted.

        Called on save and on enable, so a definition that arrived over the API
        claiming its own risk and permissions has them overwritten from the
        registry rather than believed.
        """
        for step in workflow.steps:
            application = str(
                step.parameters.get("name") or step.parameters.get("application") or ""
            )
            apply_contract(step, application=application)
        return workflow

    async def create(self, workflow: Workflow) -> tuple[Workflow | None, str]:
        """Save a new definition as a draft."""
        self._prepare(workflow)
        report = validate(workflow)

        # An invalid workflow is still saved as a draft — the builder needs
        # somewhere to put work in progress. It simply cannot be enabled.
        workflow.status = WorkflowStatus.DRAFT
        if not workflow_store.save(workflow):
            return None, "the workflow could not be written to disk"

        await bus.emit(
            Event.WORKFLOW_CREATED,
            message=f"{workflow.name} created",
            workflow_id=workflow.workflow_id,
            name=workflow.name,
            valid=report.valid,
        )
        return workflow, "" if report.valid else report.summary()

    async def update(self, workflow: Workflow) -> tuple[Workflow | None, str]:
        """Save a new *version*. Never edits the one a run is using (step 26)."""
        current = workflow_store.load(workflow.workflow_id)
        if current is not None and workflow.version <= current.version:
            workflow.version = current.version + 1

        self._prepare(workflow)
        if not workflow_store.save(workflow):
            return None, "the workflow could not be written to disk"

        # A definition that changed must not keep firing on the old schedule.
        if workflow.status is WorkflowStatus.ENABLED:
            scheduler.schedule(workflow)
            router.register(workflow)

        await bus.emit(
            Event.WORKFLOW_UPDATED,
            message=f"{workflow.name} updated to version {workflow.version}",
            workflow_id=workflow.workflow_id,
            version=workflow.version,
        )
        return workflow, ""

    def get(self, workflow_id: str, version: int | None = None) -> Workflow | None:
        return workflow_store.load(workflow_id, version)

    def list(self) -> list[Workflow]:
        return workflow_store.list()

    async def delete(self, workflow_id: str) -> bool:
        """Remove a definition. Refused while it is running."""
        if any(r.workflow.workflow_id == workflow_id for r in self._active.values()):
            return False
        scheduler.unschedule(workflow_id)
        router.unregister(workflow_id)
        return workflow_store.delete(workflow_id)

    # ---- permissions (step 13) -----------------------------------------

    async def grant(self, workflow_id: str, permissions: list[Permission]) -> tuple[bool, str]:
        """Record the user's permission grant on the definition.

        Grants are recorded against the workflow, not inferred from a run. A
        workflow cannot silently elevate: `required_permissions` is derived from
        its steps, and enabling checks the grant covers all of them, so adding a
        `delete_file` step to an approved workflow un-approves it.
        """
        workflow = workflow_store.load(workflow_id)
        if workflow is None:
            return False, "no such workflow"

        allowed = set(workflow.required_permissions)
        granted = [p for p in permissions if p in allowed]
        refused = [p for p in permissions if p not in allowed]

        workflow.approved_permissions = list(
            dict.fromkeys(list(workflow.approved_permissions) + granted)
        )
        workflow_store.save(workflow)

        if refused:
            return True, (
                "granted " + ", ".join(p.value for p in granted)
                + "; ignored " + ", ".join(p.value for p in refused)
                + " because this workflow does not ask for them"
            )
        return True, "granted " + ", ".join(p.value for p in granted)

    # ---- enable / disable (step 32) ------------------------------------

    async def enable(self, workflow_id: str) -> tuple[bool, str]:
        """Turn a workflow on. Validates, and requires its permissions first."""
        workflow = workflow_store.load(workflow_id)
        if workflow is None:
            return False, "no such workflow"

        self._prepare(workflow)
        report = validate(workflow)
        if not report.valid:
            return False, f"cannot enable an invalid workflow: {report.summary()}"

        if workflow.unapproved_permissions:
            missing = ", ".join(p.value for p in workflow.unapproved_permissions)
            await notifications.notify(
                NotificationKind.PERMISSION_REQUIRED,
                title=f"{workflow.name} needs permission",
                message=f"Grant {missing} before enabling this workflow.",
                workflow_id=workflow_id,
            )
            return False, f"needs permission: {missing}"

        workflow.status = WorkflowStatus.ENABLED
        workflow_store.save(workflow)

        scheduled = scheduler.schedule(workflow)
        registered = router.register(workflow)

        await bus.emit(
            Event.WORKFLOW_ENABLED,
            message=f"{workflow.name} enabled",
            workflow_id=workflow_id,
            scheduled=scheduled.to_dict() if scheduled else None,
            trigger_registered=registered,
        )

        if scheduled is not None:
            return True, f"enabled; next run {scheduled.next_run}"
        if registered:
            return True, f"enabled; listening for {workflow.trigger.type.value}"
        return True, "enabled; it runs when you start it"

    async def disable(self, workflow_id: str) -> tuple[bool, str]:
        workflow = workflow_store.load(workflow_id)
        if workflow is None:
            return False, "no such workflow"

        workflow.status = WorkflowStatus.DISABLED
        workflow_store.save(workflow)
        scheduler.deactivate(workflow_id)
        router.unregister(workflow_id)

        await bus.emit(
            Event.WORKFLOW_DISABLED, message=f"{workflow.name} disabled", workflow_id=workflow_id
        )
        await notifications.notify(
            NotificationKind.WORKFLOW_DISABLED,
            title=f"{workflow.name} disabled",
            message="It will not run on its schedule or triggers until you enable it again.",
            workflow_id=workflow_id,
        )
        return True, "disabled"

    # ---- running (steps 32, 40) ----------------------------------------

    @property
    def active(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._active.values()]

    def active_workflows(self) -> list[Workflow]:
        return [r.workflow for r in self._active.values()]

    async def start(
        self,
        workflow_id: str,
        *,
        reason: str = "manual",
        dry_run: bool = False,
        force: bool = False,
    ) -> StartResult:
        """Request a run. Refusals are returned, never raised."""
        workflow = workflow_store.load(workflow_id)
        if workflow is None:
            return StartResult(False, reason="no such workflow")

        if dry_run:
            # A dry run touches nothing, so it skips the conflict and
            # concurrency gates entirely — those exist to protect the desktop,
            # and a dry run does not go near it.
            execution, error = engine.start(workflow, triggered_by=reason, dry_run=True)
            if execution is not None and not error:
                await engine.run(workflow, execution)
            return StartResult(not error, execution=execution, reason=error)

        async with self._lock:
            if len(self._active) >= MAX_CONCURRENT_RUNS:
                return StartResult(
                    False,
                    reason=(
                        f"{len(self._active)} workflows are already running, which is the limit"
                    ),
                )

            conflicts = check_conflicts(workflow, self.active_workflows())
            if not conflicts.clear and not force:
                disposition = conflicts.disposition
                if disposition in {Disposition.BLOCK, Disposition.ASK_USER, Disposition.QUEUE}:
                    return StartResult(
                        False,
                        reason=f"{disposition.value}: {conflicts.summary()}",
                        conflicts=[c.to_dict() for c in conflicts.conflicts],
                    )

            execution, error = engine.start(workflow, triggered_by=reason)
            if execution is None:
                return StartResult(False, reason=error or "the run could not be created")

            if error:
                # Parked for permission, or refused by validation.
                if execution.state is ExecutionState.WAITING_FOR_PERMISSION:
                    await notifications.notify(
                        NotificationKind.PERMISSION_REQUIRED,
                        title=f"{workflow.name} needs permission",
                        message=error,
                        workflow_id=workflow_id,
                        execution_id=execution.execution_id,
                    )
                return StartResult(
                    False,
                    execution=execution,
                    reason=error,
                    needs_permissions=[p.value for p in workflow.unapproved_permissions],
                )

            run = ActiveRun(execution=execution, workflow=workflow, reason=reason)
            self._active[execution.execution_id] = run

        run.task = asyncio.create_task(self._drive(run))
        return StartResult(True, execution=execution, reason=reason)

    async def _drive(self, run: ActiveRun) -> None:
        """Run to completion, then do everything that follows from the outcome."""
        try:
            await engine.run(
                run.workflow, run.execution, cancelled=lambda: run.cancelled
            )
        except asyncio.CancelledError:
            run.execution.error = "the run was cancelled"
            run.execution.transition(ExecutionState.CANCELLED)
            execution_store.finish(run.execution)
            raise
        except Exception as exc:  # noqa: BLE001 - a crash must still close the run out
            log.exception("workflow run %s crashed", run.execution.execution_id)
            run.execution.error = f"{type(exc).__name__}: {exc}"[:300]
            run.execution.transition(ExecutionState.FAILED)
            execution_store.finish(run.execution)
        finally:
            # A run parked for approval is still live; keep it in `_active` so
            # the approval can find it, and do not report it as finished.
            if run.execution.state.terminal:
                self._active.pop(run.execution.execution_id, None)
                await self._after_run(run)

    async def _after_run(self, run: ActiveRun) -> None:
        state = run.execution.state
        scheduler.record_result(run.workflow.workflow_id, state.value)

        self._record_telemetry(run)

        if state is ExecutionState.COMPLETED:
            await notifications.notify(
                NotificationKind.WORKFLOW_COMPLETED,
                title=f"{run.workflow.name} finished",
                message=(
                    f"{len(run.execution.completed_steps)} step(s) ran, "
                    f"{len(run.execution.artifacts)} artifact(s) produced."
                ),
                workflow_id=run.workflow.workflow_id,
                execution_id=run.execution.execution_id,
            )
            # A completed workflow can trigger another one. Each hop passes
            # through `start` again, so the conflict and concurrency gates
            # apply to the chained run exactly as to a manual one.
            from workflows.triggers import on_workflow_completed

            await on_workflow_completed(run.workflow.workflow_id)

        elif state is ExecutionState.FAILED:
            await notifications.notify(
                NotificationKind.WORKFLOW_FAILED,
                title=f"{run.workflow.name} failed",
                message=run.execution.error or "the run failed",
                workflow_id=run.workflow.workflow_id,
                execution_id=run.execution.execution_id,
            )

    def _record_telemetry(self, run: ActiveRun) -> None:
        """One row per finished run, for the future learning layer (step 28).

        Tool *names*, counts, durations and outcomes. Never parameters — that is
        where a path or a typed password would be, and `learning_log.record`
        refuses a row containing them anyway. This is deliberately not learning;
        it is the honest dataset Phase 17 would train on.
        """
        try:
            from intelligence.profiles import profiles, strategy_id
            from intelligence.telemetry import StageTiming, TaskOutcome, learning_log

            execution = run.execution
            steps = run.workflow.steps
            tools = [s.action for s in steps if s.action]

            applications = [
                str(s.parameters.get("name", ""))
                for s in steps
                if s.action in {"open_application", "focus_application"} and s.parameters.get("name")
            ]
            application = applications[0] if applications else ""

            profile = profiles.get(application or "unknown")
            method = profile.preferred_method.value if profile.preferred_method else "unknown"

            verdicts = [r.verification for r in execution.completed_steps]
            if not verdicts:
                verification = "unknown"
            elif "fail" in verdicts:
                verification = "fail"
            elif "uncertain" in verdicts:
                verification = "uncertain"
            elif all(v == "skipped" for v in verdicts):
                verification = "unknown"
            else:
                verification = "pass"

            learning_log.record(
                TaskOutcome(
                    task_id=execution.execution_id,
                    goal=run.workflow.name,
                    application=application,
                    strategy=strategy_id(application or "workflow", method, "workflow"),
                    complexity="workflow",
                    tools=tools,
                    observation_sources=[s.value for s in profile.observation_sources[:2]],
                    step_count=len(steps),
                    completed_count=sum(
                        1 for r in execution.completed_steps if r.success and not r.skipped
                    ),
                    failed_count=sum(
                        1 for r in execution.completed_steps if not r.success and not r.skipped
                    ),
                    recovery_attempts=max(
                        0, sum(max(0, r.attempts - 1) for r in execution.completed_steps)
                    ),
                    success=execution.state is ExecutionState.COMPLETED,
                    verification=verification,
                    # Nothing measured a confidence for a workflow run, so it
                    # stays null rather than being defaulted to a number that
                    # would train a model on fiction.
                    confidence=None,
                    timings=StageTiming(
                        execution_ms=sum(r.duration_ms for r in execution.completed_steps),
                        total_ms=sum(r.duration_ms for r in execution.completed_steps),
                    ),
                    environment={"triggered_by": execution.triggered_by},
                )
            )
        except Exception as exc:  # noqa: BLE001 - telemetry must never fail a run
            log.debug("could not record workflow telemetry: %s", exc)

    # ---- control (step 32) ---------------------------------------------

    def execution(self, execution_id: str) -> WorkflowExecution | None:
        run = self._active.get(execution_id)
        if run is not None:
            return run.execution
        return execution_store.load(execution_id)

    async def pause(self, execution_id: str) -> tuple[bool, str]:
        run = self._active.get(execution_id)
        if run is None:
            return False, "that run is not active"
        run.cancelled = False
        ok = await engine.pause(run.execution)
        return ok, "paused at the next step boundary" if ok else "this run cannot be paused"

    async def resume(self, execution_id: str) -> tuple[bool, str]:
        """Continue a paused run from its checkpoint.

        Steps that already settled are not repeated — the engine skips anything
        in `completed_ids`, so a resume continues rather than replaying actions
        that already had their effect.
        """
        run = self._active.get(execution_id)
        execution = run.execution if run else execution_store.load(execution_id)
        if execution is None:
            return False, "no such run"
        if execution.state is not ExecutionState.PAUSED:
            return False, f"a run in state '{execution.state.value}' cannot be resumed"

        workflow = workflow_store.load(execution.workflow_id, execution.workflow_version)
        if workflow is None:
            return False, "the workflow definition this run started with is no longer available"

        if run is None:
            run = ActiveRun(execution=execution, workflow=workflow, reason="resumed")
            self._active[execution_id] = run

        run.cancelled = False
        run.task = asyncio.create_task(self._drive(run))
        await bus.emit(
            Event.WORKFLOW_RESUMED,
            task_id=execution_id,
            message=f"{workflow.name} resumed",
            workflow_id=workflow.workflow_id,
            execution_id=execution_id,
        )
        return True, "resumed"

    async def cancel(self, execution_id: str) -> tuple[bool, str]:
        run = self._active.get(execution_id)
        if run is None:
            execution = execution_store.load(execution_id)
            if execution is None:
                return False, "no such run"
            ok = await engine.cancel(execution)
            return ok, "cancelled" if ok else "this run has already finished"

        # Ask first, so the cancel lands at a step boundary rather than
        # mid-gesture. The hard cancel is the fallback, not the first move.
        run.cancelled = True
        if run.task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(run.task), timeout=10.0)
            except asyncio.TimeoutError:
                run.task.cancel()
            except Exception:  # noqa: BLE001
                pass

        self._active.pop(execution_id, None)
        return True, "cancelled"

    async def approve(self, execution_id: str, approved: bool) -> tuple[bool, str]:
        """Answer a pending approval, and continue the run if it was granted."""
        run = self._active.get(execution_id)
        execution = run.execution if run else execution_store.load(execution_id)
        if execution is None:
            return False, "no such run"

        handled, verdict = await engine.approve(execution, approved)
        if not handled:
            return False, verdict

        if not approved:
            if run is not None:
                self._active.pop(execution_id, None)
                await self._after_run(run)
            return True, "denied"

        workflow = (
            run.workflow
            if run
            else workflow_store.load(execution.workflow_id, execution.workflow_version)
        )
        if workflow is None:
            return False, "the workflow definition is no longer available"

        if run is None:
            run = ActiveRun(execution=execution, workflow=workflow, reason="approved")
            self._active[execution_id] = run
        run.task = asyncio.create_task(self._drive(run))
        return True, "approved"

    async def dry_run(self, workflow_id: str) -> dict[str, Any] | None:
        workflow = workflow_store.load(workflow_id)
        if workflow is None:
            return None
        return await engine.dry_run(workflow)

    # ---- triggers (step 30) --------------------------------------------

    async def on_trigger(self, workflow_id: str, event: TriggerEvent, reason: str) -> None:
        """A registered trigger matched. This is a request, not an execution.

        Everything a manual run passes through — validation, permissions,
        conflicts, the concurrency ceiling — applies identically. A workflow
        gains nothing by being started by a file appearing.
        """
        result = await self.start(workflow_id, reason=f"trigger: {reason}")
        if not result.started:
            log.info(
                "trigger for workflow %s did not start a run: %s", workflow_id, result.reason
            )

    async def on_schedule(self, workflow_id: str, reason: str) -> None:
        result = await self.start(workflow_id, reason=reason)
        if not result.started:
            log.info("scheduled workflow %s did not start: %s", workflow_id, result.reason)
            scheduler.record_result(workflow_id, f"did not start: {result.reason}"[:120])

    # ---- startup / shutdown ---------------------------------------------

    async def startup(self) -> dict[str, Any]:
        """Restore schedules and triggers; report interrupted runs (step 18)."""
        router.set_handler(self.on_trigger)
        scheduler.set_runner(self.on_schedule)

        interrupted = execution_store.sweep()
        for execution in interrupted:
            await notifications.notify(
                NotificationKind.WORKFLOW_PAUSED,
                title="A workflow was interrupted",
                message=(
                    f"'{execution.workflow_id}' stopped at step '{execution.current_step}' when "
                    "Nexus last shut down. Resuming is your decision."
                ),
                workflow_id=execution.workflow_id,
                execution_id=execution.execution_id,
            )

        restored = scheduler.load()

        registered = 0
        rescheduled = 0
        for workflow in workflow_store.list():
            if workflow.status is not WorkflowStatus.ENABLED:
                continue
            if router.register(workflow):
                registered += 1
            if scheduler.schedule(workflow) is not None:
                rescheduled += 1

        scheduler.start()
        from workflows.triggers import application_watcher, file_watcher

        file_watcher.start()
        application_watcher.start()

        summary = {
            "interrupted_runs": len(interrupted),
            "schedules_restored": restored,
            "schedules_active": rescheduled,
            "triggers_registered": registered,
            "missed_runs": scheduler.missed(),
        }
        log.info(
            "workflows ready — %d schedule(s), %d trigger(s), %d interrupted run(s)",
            rescheduled, registered, len(interrupted),
        )
        return summary

    async def shutdown(self) -> None:
        from workflows.triggers import application_watcher, file_watcher

        await scheduler.stop()
        await file_watcher.stop()
        await application_watcher.stop()

        for execution_id in list(self._active):
            run = self._active.get(execution_id)
            if run is None:
                continue
            run.cancelled = True
            if run.task is not None:
                run.task.cancel()
        self._active.clear()

    def status(self) -> dict[str, Any]:
        from workflows.triggers import application_watcher, file_watcher

        return {
            "active_runs": self.active,
            "max_concurrent": MAX_CONCURRENT_RUNS,
            "schedules": scheduler.snapshot(),
            "scheduler_running": scheduler.running,
            "missed_runs": scheduler.missed(),
            "trigger_registrations": router.registrations,
            "file_watcher_running": file_watcher.running,
            "application_watcher_running": application_watcher.running,
        }


manager = WorkflowManager()
