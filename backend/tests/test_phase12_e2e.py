"""Phase 12 end-to-end and failure behaviour: steps 45 and 46.

The spec's ten end-to-end scenarios and its failure matrix, driven through
`manager` — the same entry point the API and the scheduler use — so what is
tested is the real path, not a shortcut into the engine.

The executor is faked. That is a deliberate boundary and worth being precise
about what it does and does not prove: everything above `agent.executor` is
real here — validation, permission gating, conflict detection, wave ordering,
parallel batching, checkpointing, recovery classification, state transitions,
persistence, triggers and the scheduler. What is *not* proven here is that
Chrome actually opens, because a test that opens Chrome cannot run
unattended. That half is verified by running a real workflow against the real
desktop, recorded in the phase report rather than claimed here.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

import app.config as config_module
from workflows.models import (
    Condition,
    ConditionCheck,
    ExecutionState,
    ResourceLimits,
    RetryPolicy,
    ScheduleKind,
    Trigger,
    TriggerType,
    Workflow,
    WorkflowStatus,
    WorkflowStep,
)
from workflows.toolmap import apply_contract


class FakeOutcome:
    def __init__(self, success=True, error="", policy_blocked=False, permission_denied=False,
                 hijacked=False, data=None, evidence=None):
        self.success = success
        self.error = error
        self.policy_blocked = policy_blocked
        self.permission_denied = permission_denied
        self.hijacked = hijacked
        self.result = {"message": "done", "data": data or {}, "evidence": evidence}
        self.verification = None
        self.observation = None


@pytest.fixture
def clean(tmp_path, monkeypatch):
    """A fresh data dir and empty singletons.

    `DATA_DIR` is repointed on the module rather than on `settings`, because
    `settings.data_dir` reads the module-level constant at call time — setting
    the field would leave every store writing to the real `data/`.
    """
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")

    from workflows.notifications import notifications
    from workflows.scheduler import scheduler
    from workflows.triggers import router

    router.clear()
    scheduler.clear()
    notifications.clear()
    yield tmp_path
    router.clear()
    scheduler.clear()
    notifications.clear()


@pytest.fixture
def fake_executor(monkeypatch):
    """Records every tool the run actually reached the executor with."""
    calls: list[str] = []

    async def run(plan_step, task_id=""):
        calls.append(plan_step.tool)
        return FakeOutcome()

    from agent import executor as executor_module

    monkeypatch.setattr(executor_module.executor, "run", run)
    return calls


@pytest.fixture
def fresh_manager():
    from workflows.manager import WorkflowManager

    return WorkflowManager()


def action(step_id: str, tool: str, params=None, **kwargs) -> WorkflowStep:
    step = WorkflowStep(
        step_id=step_id,
        action=tool,
        parameters=params or {},
        description=f"{tool} for {step_id}",
        **kwargs,
    )
    return apply_contract(step)


def workflow_of(*steps: WorkflowStep, name="E2E", **kwargs) -> Workflow:
    return Workflow(name=name, steps=list(steps), **kwargs)


async def save_and_enable(manager, workflow: Workflow) -> Workflow:
    """Create, grant everything it asks for, and enable it."""
    saved, _ = await manager.create(workflow)
    assert saved is not None
    if saved.required_permissions:
        await manager.grant(saved.workflow_id, list(saved.required_permissions))
    ok, message = await manager.enable(saved.workflow_id)
    assert ok, message
    return manager.get(saved.workflow_id)


# ---------------------------------------------------------------------------
# Step 45 — the ten end-to-end scenarios
# ---------------------------------------------------------------------------


class TestEndToEnd:
    async def test_1_a_scheduled_workflow_runs_and_verifies(
        self, clean, fake_executor, fresh_manager
    ):
        """"Open Chrome every weekday at 9 AM": schedule -> start -> verify."""
        from workflows.scheduler import scheduler

        workflow = workflow_of(
            action("open_chrome", "open_application", {"name": "chrome"}),
            action("confirm", "wait_for_window", {"title_contains": "chrome"},
                   depends_on=["open_chrome"]),
            name="Morning Chrome",
            trigger=Trigger(
                type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.WEEKDAYS, at="09:00"
            ),
        )
        saved = await save_and_enable(fresh_manager, workflow)

        entry = next(e for e in scheduler.snapshot() if e["workflow_id"] == saved.workflow_id)
        assert entry["next_run"], "enabling a scheduled workflow must schedule it"

        scheduler.set_runner(fresh_manager.on_schedule)
        started = await scheduler.tick(
            now=datetime.fromisoformat(entry["next_run"]) + timedelta(seconds=5)
        )
        assert started == [saved.workflow_id]

        run = fresh_manager.active[0] if fresh_manager.active else None
        if run is not None:
            import asyncio

            await asyncio.sleep(0)
            for task in list(getattr(fresh_manager, "_active", {}).values()):
                if task.task is not None:
                    await task.task

        assert "open_application" in fake_executor
        assert "wait_for_window" in fake_executor

    async def test_2_independent_launches_are_batched_together(
        self, clean, fake_executor, fresh_manager
    ):
        """"Open Chrome and VS Code": parallel where safe — and it is not safe
        for two desktop launches, so they are batched apart."""
        from workflows.engine import parallel_batches

        steps = [
            action("chrome", "open_application", {"name": "chrome"}),
            action("code", "open_application", {"name": "code"}),
        ]
        batches = parallel_batches(steps, max_parallel=4)
        assert all(len(b) == 1 for b in batches), "two runs cannot share the foreground"

        readonly = [action("a", "get_system_info"), action("b", "list_processes")]
        assert len(parallel_batches(readonly, max_parallel=4)) == 1

    async def test_3_dependency_ordering_is_respected(self, clean, fake_executor, fresh_manager):
        """"Open VS Code, then open my project": the project waits for the editor."""
        workflow = workflow_of(
            action("editor", "open_application", {"name": "code"}),
            action("await", "wait_for_window", {"title_contains": "code"},
                   depends_on=["editor"]),
            action("project", "open_folder", {"location": "documents"}, depends_on=["await"]),
            name="Project Startup",
        )
        saved = await save_and_enable(fresh_manager, workflow)
        result = await fresh_manager.start(saved.workflow_id)
        assert result.started
        await self._drain(fresh_manager)

        assert fake_executor == ["open_application", "wait_for_window", "open_folder"]

    async def test_4_a_file_trigger_starts_a_run(self, clean, fake_executor, fresh_manager):
        """"When a CSV appears in my approved folder, organize it"."""
        from workflows.triggers import TriggerEvent, router

        workflow = workflow_of(
            action("survey", "list_directory", {"location": "downloads"}),
            name="CSV Filing",
            trigger=Trigger(
                type=TriggerType.FILE_EVENT, extensions=["csv"], event_name="file_created"
            ),
        )
        saved = await save_and_enable(fresh_manager, workflow)
        router.set_handler(fresh_manager.on_trigger)

        fired = await router.dispatch(
            TriggerEvent(
                type=TriggerType.FILE_EVENT,
                subject="report.csv",
                extension="csv",
                detail={"event": "file_created"},
            )
        )
        assert fired == [saved.workflow_id]
        await self._drain(fresh_manager)
        assert "list_directory" in fake_executor

    async def test_4b_a_non_matching_file_does_not_start_a_run(
        self, clean, fake_executor, fresh_manager
    ):
        from workflows.triggers import TriggerEvent, router

        workflow = workflow_of(
            action("survey", "list_directory", {"location": "downloads"}),
            name="CSV Filing",
            trigger=Trigger(type=TriggerType.FILE_EVENT, extensions=["csv"]),
        )
        await save_and_enable(fresh_manager, workflow)
        router.set_handler(fresh_manager.on_trigger)

        fired = await router.dispatch(
            TriggerEvent(type=TriggerType.FILE_EVENT, subject="setup.exe", extension="exe")
        )
        assert fired == []
        assert fake_executor == []

    async def test_5_a_permission_required_workflow_parks(self, clean, fresh_manager):
        workflow = workflow_of(
            action("write", "write_file", {"path": "documents/x.md", "content": "hi"}),
            name="Needs Permission",
        )
        saved, _ = await fresh_manager.create(workflow)
        result = await fresh_manager.start(saved.workflow_id)

        assert not result.started
        assert result.execution.state is ExecutionState.WAITING_FOR_PERMISSION
        assert "filesystem.write" in result.needs_permissions

    async def test_5b_granting_the_permission_lets_it_run(
        self, clean, fake_executor, fresh_manager
    ):
        workflow = workflow_of(
            action("write", "write_file", {"path": "documents/x.md", "content": "hi"}),
            name="Needs Permission",
        )
        saved = await save_and_enable(fresh_manager, workflow)
        result = await fresh_manager.start(saved.workflow_id)
        assert result.started
        await self._drain(fresh_manager)
        assert "write_file" in fake_executor

    async def test_6_pausing_stops_the_run_safely(self, clean, monkeypatch, fresh_manager):
        """A pause must land at a step boundary, not mid-gesture."""
        import asyncio

        started = asyncio.Event()
        release = asyncio.Event()
        calls: list[str] = []

        async def slow(plan_step, task_id=""):
            calls.append(plan_step.tool)
            started.set()
            await release.wait()
            return FakeOutcome()

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", slow)

        workflow = workflow_of(
            action("a", "take_screenshot"),
            action("b", "take_screenshot", depends_on=["a"]),
            action("c", "take_screenshot", depends_on=["b"]),
            name="Pausable",
        )
        saved = await save_and_enable(fresh_manager, workflow)
        result = await fresh_manager.start(saved.workflow_id)
        await started.wait()

        ok, _ = await fresh_manager.pause(result.execution.execution_id)
        release.set()
        await self._drain(fresh_manager)

        assert ok
        assert result.execution.state is ExecutionState.PAUSED
        assert len(calls) < 3, "the run must stop rather than finishing every step"

    async def test_7_resuming_does_not_repeat_settled_steps(
        self, clean, fake_executor, fresh_manager
    ):
        """Step 19: never blindly replay actions that may have side effects."""
        from workflows.engine import engine
        from workflows.models import StepResult

        workflow = workflow_of(
            action("a", "take_screenshot"),
            action("b", "take_screenshot", depends_on=["a"]),
            name="Resumable",
        )
        saved = await save_and_enable(fresh_manager, workflow)

        execution, _ = engine.start(saved)
        execution.transition(ExecutionState.RUNNING)
        execution.record(StepResult(step_id="a", success=True, verification="pass"))
        execution.transition(ExecutionState.PAUSED)

        await engine.run(saved, execution)
        assert execution.state is ExecutionState.COMPLETED
        assert fake_executor == ["take_screenshot"], "step 'a' must not run twice"

    async def test_8_cancelling_stops_further_actions(self, clean, monkeypatch, fresh_manager):
        import asyncio

        started = asyncio.Event()
        calls: list[str] = []

        async def slow(plan_step, task_id=""):
            calls.append(plan_step.tool)
            started.set()
            await asyncio.sleep(0.05)
            return FakeOutcome()

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", slow)

        workflow = workflow_of(
            *[action(f"s{i}", "take_screenshot", depends_on=[f"s{i-1}"] if i else [])
              for i in range(6)],
            name="Cancellable",
        )
        saved = await save_and_enable(fresh_manager, workflow)
        result = await fresh_manager.start(saved.workflow_id)
        await started.wait()

        await fresh_manager.cancel(result.execution.execution_id)
        settled = len(calls)
        await asyncio.sleep(0.2)

        assert result.execution.state is ExecutionState.CANCELLED
        assert len(calls) == settled, "no further actions after a cancel"

    async def test_9_a_failure_recovers_then_continues(self, clean, monkeypatch, fresh_manager):
        attempts = 0

        async def flaky(plan_step, task_id=""):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return FakeOutcome(success=False, error="the window was not found")
            return FakeOutcome()

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", flaky)
        monkeypatch.setattr(
            "workflows.recovery.reobserve", lambda: _async_str("re-observed")
        )

        workflow = workflow_of(
            action("a", "take_screenshot", retry=RetryPolicy(max_attempts=3, backoff_seconds=0)),
            name="Flaky",
        )
        saved = await save_and_enable(fresh_manager, workflow)
        result = await fresh_manager.start(saved.workflow_id)
        await self._drain(fresh_manager)

        assert result.execution.state is ExecutionState.COMPLETED
        assert attempts == 2

    async def test_10_an_interrupted_run_is_paused_never_resumed(self, clean, fresh_manager):
        """Step 18: after a restart the desktop has moved on."""
        from workflows.engine import engine
        from workflows.store import executions as execution_store

        workflow = workflow_of(action("a", "take_screenshot"), name="Interrupted")
        saved = await save_and_enable(fresh_manager, workflow)

        execution, _ = engine.start(saved)
        execution.transition(ExecutionState.RUNNING)
        execution_store.save(execution)

        recovered = execution_store.sweep()
        assert [e.execution_id for e in recovered] == [execution.execution_id]
        assert recovered[0].state is ExecutionState.PAUSED
        assert "resume is your decision" in recovered[0].error

    # -- helper ---------------------------------------------------------

    @staticmethod
    async def _drain(manager) -> None:
        """Wait for every run the manager started."""
        import asyncio

        for _ in range(200):
            tasks = [r.task for r in manager._active.values() if r.task is not None]
            if not tasks:
                await asyncio.sleep(0)
                break
            await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(0)


async def _async_str(value: str) -> str:
    return value


# ---------------------------------------------------------------------------
# Step 46 — failure testing
# ---------------------------------------------------------------------------


class TestFailures:
    """Every failure must produce a safe state."""

    async def test_an_invalid_trigger_downgrades_to_manual(self, clean, fresh_manager):
        from workflows.planner import DraftTrigger

        assert DraftTrigger(type="nonsense").to_trigger().type is TriggerType.MANUAL

    async def test_an_invalid_action_fails_validation_not_execution(self, clean, fresh_manager):
        workflow = Workflow(
            name="Broken",
            steps=[WorkflowStep(step_id="a", action="not_a_tool", description="d")],
        )
        saved, warning = await fresh_manager.create(workflow)
        assert saved is not None, "a draft is still saved so the builder can fix it"
        assert "not a registered tool" in warning

        ok, message = await fresh_manager.enable(saved.workflow_id)
        assert not ok and "invalid" in message

    async def test_a_missing_application_fails_the_run_safely(
        self, clean, monkeypatch, fresh_manager
    ):
        async def missing(plan_step, task_id=""):
            return FakeOutcome(success=False, error="could not find application 'frobnicator'")

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", missing)
        monkeypatch.setattr("workflows.recovery.reobserve", lambda: _async_str("nothing"))

        workflow = workflow_of(
            action("a", "open_application", {"name": "frobnicator"}), name="Missing"
        )
        saved = await save_and_enable(fresh_manager, workflow)
        result = await fresh_manager.start(saved.workflow_id)
        await TestEndToEnd._drain(fresh_manager)

        assert result.execution.state is ExecutionState.FAILED
        assert result.execution.error

    async def test_a_permission_denial_is_not_retried(self, clean, monkeypatch, fresh_manager):
        calls = 0

        async def denied(plan_step, task_id=""):
            nonlocal calls
            calls += 1
            return FakeOutcome(
                success=False, error="you declined permission", permission_denied=True
            )

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", denied)

        workflow = workflow_of(
            action("a", "take_screenshot", retry=RetryPolicy(max_attempts=3, backoff_seconds=0)),
            name="Denied",
        )
        saved = await save_and_enable(fresh_manager, workflow)
        result = await fresh_manager.start(saved.workflow_id)
        await TestEndToEnd._drain(fresh_manager)

        assert calls == 1, "a refusal must never be retried"
        assert result.execution.state is ExecutionState.FAILED

    async def test_a_policy_block_is_not_retried(self, clean, monkeypatch, fresh_manager):
        calls = 0

        async def blocked(plan_step, task_id=""):
            nonlocal calls
            calls += 1
            return FakeOutcome(success=False, error="blocked by policy", policy_blocked=True)

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", blocked)

        workflow = workflow_of(
            action("a", "take_screenshot", retry=RetryPolicy(max_attempts=3, backoff_seconds=0)),
            name="Blocked",
        )
        saved = await save_and_enable(fresh_manager, workflow)
        await fresh_manager.start(saved.workflow_id)
        await TestEndToEnd._drain(fresh_manager)
        assert calls == 1

    async def test_ai_being_unavailable_refuses_rather_than_inventing(self, clean, monkeypatch):
        """No model, no workflow. Never a plausible-looking guess."""
        from ai import nvidia_client
        from workflows.planner import PlanningRefused, planner

        class Unconfigured:
            configured = False

        monkeypatch.setattr(nvidia_client, "get_ai", lambda: Unconfigured())

        with pytest.raises(PlanningRefused, match="NVIDIA_API_KEY"):
            await planner.from_text("arrange my quarterly reporting pipeline somehow")

    async def test_a_workflow_timeout_fails_safely(self, clean, monkeypatch, fresh_manager):
        import asyncio

        async def slow(plan_step, task_id=""):
            await asyncio.sleep(0.05)
            return FakeOutcome()

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", slow)

        workflow = workflow_of(
            *[action(f"s{i}", "take_screenshot", depends_on=[f"s{i-1}"] if i else [])
              for i in range(5)],
            name="Slow",
            limits=ResourceLimits(max_runtime_seconds=0.05),
        )
        saved = await save_and_enable(fresh_manager, workflow)
        result = await fresh_manager.start(saved.workflow_id)
        await TestEndToEnd._drain(fresh_manager)

        assert result.execution.state is ExecutionState.FAILED
        assert "runtime limit" in result.execution.error

    async def test_a_conflicting_workflow_is_refused_not_run(
        self, clean, monkeypatch, fresh_manager
    ):
        """Step 40: never allow unsafe concurrent execution."""
        import asyncio

        release = asyncio.Event()
        started = asyncio.Event()

        async def slow(plan_step, task_id=""):
            started.set()
            await release.wait()
            return FakeOutcome()

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", slow)

        first = await save_and_enable(
            fresh_manager,
            workflow_of(action("a", "open_application", {"name": "chrome"}), name="First"),
        )
        second = await save_and_enable(
            fresh_manager,
            workflow_of(action("b", "open_application", {"name": "code"}), name="Second"),
        )

        await fresh_manager.start(first.workflow_id)
        await started.wait()

        blocked = await fresh_manager.start(second.workflow_id)
        assert not blocked.started
        assert blocked.conflicts, "the refusal must say what it conflicts with"

        release.set()
        await TestEndToEnd._drain(fresh_manager)

    async def test_the_same_workflow_cannot_run_twice_at_once(
        self, clean, monkeypatch, fresh_manager
    ):
        import asyncio

        release = asyncio.Event()
        started = asyncio.Event()

        async def slow(plan_step, task_id=""):
            started.set()
            await release.wait()
            return FakeOutcome()

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", slow)

        saved = await save_and_enable(
            fresh_manager, workflow_of(action("a", "take_screenshot"), name="Once")
        )
        await fresh_manager.start(saved.workflow_id)
        await started.wait()

        again = await fresh_manager.start(saved.workflow_id)
        assert not again.started
        assert "already running" in again.reason

        release.set()
        await TestEndToEnd._drain(fresh_manager)

    async def test_a_crashing_step_closes_the_run_out(self, clean, monkeypatch, fresh_manager):
        """A tool raising must not leave a run stuck in RUNNING forever."""

        async def crash(plan_step, task_id=""):
            raise RuntimeError("the tool exploded")

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", crash)

        saved = await save_and_enable(
            fresh_manager, workflow_of(action("a", "take_screenshot"), name="Crash")
        )
        result = await fresh_manager.start(saved.workflow_id)
        await TestEndToEnd._drain(fresh_manager)

        assert result.execution.state.terminal
        assert "RuntimeError" in result.execution.error

    async def test_a_precondition_that_fails_skips_rather_than_failing(
        self, clean, fake_executor, fresh_manager
    ):
        workflow = workflow_of(
            WorkflowStep(
                step_id="guarded",
                action="take_screenshot",
                description="only if a ghost is running",
                preconditions=[
                    Condition(
                        check=ConditionCheck.APPLICATION_RUNNING,
                        subject="definitely_not_a_real_process_xyz",
                    )
                ],
            ),
            name="Guarded",
        )
        saved = await save_and_enable(fresh_manager, workflow)
        result = await fresh_manager.start(saved.workflow_id)
        await TestEndToEnd._drain(fresh_manager)

        assert result.execution.state is ExecutionState.COMPLETED
        assert result.execution.completed_steps[0].skipped
        assert fake_executor == []

    async def test_deleting_a_running_workflow_is_refused(
        self, clean, monkeypatch, fresh_manager
    ):
        import asyncio

        release = asyncio.Event()
        started = asyncio.Event()

        async def slow(plan_step, task_id=""):
            started.set()
            await release.wait()
            return FakeOutcome()

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", slow)

        saved = await save_and_enable(
            fresh_manager, workflow_of(action("a", "take_screenshot"), name="Busy")
        )
        await fresh_manager.start(saved.workflow_id)
        await started.wait()

        assert await fresh_manager.delete(saved.workflow_id) is False

        release.set()
        await TestEndToEnd._drain(fresh_manager)


# ---------------------------------------------------------------------------
# Artifacts, history and telemetry (steps 24, 25, 28)
# ---------------------------------------------------------------------------


class TestOutputs:
    async def test_artifacts_are_captured_from_step_results(
        self, clean, monkeypatch, fresh_manager
    ):
        async def producing(plan_step, task_id=""):
            return FakeOutcome(
                data={"path": "C:/Users/x/Documents/report.md"}, evidence="C:/shots/1.png"
            )

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", producing)

        saved = await save_and_enable(
            fresh_manager, workflow_of(action("a", "take_screenshot"), name="Producer")
        )
        result = await fresh_manager.start(saved.workflow_id)
        await TestEndToEnd._drain(fresh_manager)

        kinds = {a.type for a in result.execution.artifacts}
        assert "screenshot" in kinds and "file" in kinds

    async def test_artifacts_are_capped(self, clean, monkeypatch, fresh_manager):
        from workflows.models import Artifact, WorkflowExecution

        execution = WorkflowExecution(workflow_id="wf")
        for i in range(10):
            execution.add_artifact(Artifact(type="file", value=f"{i}"), limit=3)
        assert len(execution.artifacts) == 3

    async def test_a_finished_run_is_written_to_history(
        self, clean, fake_executor, fresh_manager
    ):
        from workflows.store import executions as execution_store

        saved = await save_and_enable(
            fresh_manager, workflow_of(action("a", "take_screenshot"), name="Historic")
        )
        await fresh_manager.start(saved.workflow_id)
        await TestEndToEnd._drain(fresh_manager)

        rows = execution_store.history(workflow_id=saved.workflow_id)
        assert len(rows) == 1
        assert rows[0]["state"] == "completed"

    async def test_a_finished_run_writes_one_telemetry_row(
        self, clean, fake_executor, fresh_manager
    ):
        from intelligence.telemetry import learning_log

        saved = await save_and_enable(
            fresh_manager, workflow_of(action("a", "take_screenshot"), name="Measured")
        )
        await fresh_manager.start(saved.workflow_id)
        await TestEndToEnd._drain(fresh_manager)

        rows = learning_log.rows()
        assert len(rows) == 1
        assert rows[0]["complexity"] == "workflow"
        assert rows[0]["confidence"] is None, "nothing measured it, so it stays null"

    async def test_enabling_and_disabling_round_trips(self, clean, fresh_manager):
        from workflows.scheduler import scheduler

        saved = await save_and_enable(
            fresh_manager,
            workflow_of(
                action("a", "take_screenshot"),
                name="Toggle",
                trigger=Trigger(
                    type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.DAILY, at="09:00"
                ),
            ),
        )
        assert scheduler.snapshot()[0]["active"] is True

        ok, _ = await fresh_manager.disable(saved.workflow_id)
        assert ok
        assert scheduler.snapshot()[0]["active"] is False
        assert fresh_manager.get(saved.workflow_id).status is WorkflowStatus.DISABLED
