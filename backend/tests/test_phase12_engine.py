"""Phase 12 engine and persistence: steps 12, 15, 16, 18, 19, 20, 43.

The load-bearing tests are again the refusals: dry run must not execute, a
refusal must not be retried, an interrupted run must not resume itself, and a
tampered definition must not load.
"""

from __future__ import annotations

import json

import pytest

import app.config as config_module
from intelligence.actions import RiskLevel
from workflows.engine import WorkflowEngine, evaluate_condition
from workflows.models import (
    Condition,
    ConditionCheck,
    ExecutionState,
    Permission,
    RetryPolicy,
    StepKind,
    StepResult,
    Verification,
    Workflow,
    WorkflowExecution,
    WorkflowStep,
)
from workflows.store import ExecutionStore, WorkflowStore


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    return tmp_path


def step(step_id: str, action: str = "take_screenshot", **kwargs) -> WorkflowStep:
    base = {"description": f"do {step_id}", "parameters": {}}
    base.update(kwargs)
    return WorkflowStep(step_id=step_id, action=action, **base)


def flow(*steps: WorkflowStep, **kwargs) -> Workflow:
    return Workflow(name="Test", steps=list(steps), **kwargs)


class FakeOutcome:
    def __init__(self, success=True, error="", policy_blocked=False, permission_denied=False,
                 hijacked=False):
        self.success = success
        self.error = error
        self.policy_blocked = policy_blocked
        self.permission_denied = permission_denied
        self.hijacked = hijacked
        self.result = {"message": "done", "data": {}, "evidence": None}
        self.verification = None
        self.observation = None


class TestPersistence:
    def test_a_workflow_round_trips_through_disk(self, isolated):
        store = WorkflowStore()
        original = flow(step("a"))
        assert store.save(original)
        loaded = store.load(original.workflow_id)
        assert loaded is not None
        assert loaded.name == "Test"

    def test_versions_are_kept_not_overwritten(self, isolated):
        store = WorkflowStore()
        v1 = flow(step("a"))
        store.save(v1)
        v2 = v1.next_version()
        v2.steps.append(step("b"))
        store.save(v2)

        assert store.versions(v1.workflow_id) == [1, 2]
        assert len(store.load(v1.workflow_id, version=1).steps) == 1
        assert len(store.load(v1.workflow_id, version=2).steps) == 2
        assert store.load(v1.workflow_id).version == 2  # latest by default

    def test_a_tampered_definition_is_refused(self, isolated):
        """A definition runs unattended on a schedule; an unverifiable one must not."""
        store = WorkflowStore()
        original = flow(step("a"))
        store.save(original)

        path = store.directory / f"{original.workflow_id}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["versions"]["1"]["steps"][0]["action"] = "delete_file"
        path.write_text(json.dumps(payload), encoding="utf-8")

        assert store.load(original.workflow_id) is None
        assert store.list() == []

    def test_a_tampered_definition_is_not_extended(self, isolated):
        store = WorkflowStore()
        original = flow(step("a"))
        store.save(original)
        path = store.directory / f"{original.workflow_id}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["latest_version"] = 99
        path.write_text(json.dumps(payload), encoding="utf-8")

        assert store.save(original.next_version()) is False

    def test_missing_workflows_return_none(self, isolated):
        assert WorkflowStore().load("nope") is None
        assert WorkflowStore().versions("nope") == []

    def test_delete(self, isolated):
        store = WorkflowStore()
        workflow = flow(step("a"))
        store.save(workflow)
        assert store.delete(workflow.workflow_id)
        assert not store.delete(workflow.workflow_id)

    def test_an_execution_checkpoints_and_reloads(self, isolated):
        store = ExecutionStore()
        execution = WorkflowExecution(workflow_id="wf")
        execution.record(StepResult(step_id="a", success=True))
        assert store.save(execution)
        reloaded = store.load(execution.execution_id)
        assert reloaded is not None
        assert reloaded.completed_ids == {"a"}

    def test_finished_runs_move_to_history(self, isolated):
        store = ExecutionStore()
        execution = WorkflowExecution(workflow_id="wf")
        execution.transition(ExecutionState.VALIDATING)
        execution.transition(ExecutionState.READY)
        execution.transition(ExecutionState.RUNNING)
        execution.transition(ExecutionState.COMPLETED)
        store.finish(execution)

        assert store.load(execution.execution_id) is None  # live checkpoint gone
        assert len(store.history()) == 1

    def test_history_can_be_filtered(self, isolated):
        store = ExecutionStore()
        for workflow_id in ("wf_a", "wf_b"):
            execution = WorkflowExecution(workflow_id=workflow_id)
            store.finish(execution)
        assert len(store.history(workflow_id="wf_a")) == 1

    def test_an_interrupted_run_is_paused_never_resumed(self, isolated):
        """Step 18: after a crash the desktop has moved on; resuming is the user's call."""
        store = ExecutionStore()
        execution = WorkflowExecution(workflow_id="wf")
        execution.transition(ExecutionState.VALIDATING)
        execution.transition(ExecutionState.READY)
        execution.transition(ExecutionState.RUNNING)
        execution.current_step = "step_2"
        store.save(execution)

        interrupted = ExecutionStore().sweep()
        assert [e.execution_id for e in interrupted] == [execution.execution_id]
        assert store.load(execution.execution_id).state is ExecutionState.PAUSED

    def test_sweeping_twice_does_not_re_report(self, isolated):
        store = ExecutionStore()
        execution = WorkflowExecution(workflow_id="wf")
        execution.transition(ExecutionState.VALIDATING)
        execution.transition(ExecutionState.READY)
        execution.transition(ExecutionState.RUNNING)
        store.save(execution)
        assert len(store.sweep()) == 1
        assert store.sweep() == []


class TestDryRun:
    async def test_dry_run_reports_without_executing(self, isolated):
        report = await WorkflowEngine().dry_run(
            flow(step("a"), step("b", risk=RiskLevel.MEDIUM,
                                 verification=Verification(method="filesystem")))
        )
        assert report["executed"] is False
        assert len(report["steps"]) == 2
        assert report["risk"] == "MEDIUM"

    async def test_dry_run_reports_validation_problems(self, isolated):
        report = await WorkflowEngine().dry_run(flow(step("a", action="run_shell")))
        assert report["valid"] is False
        assert report["validation"]["errors"]

    async def test_a_dry_run_execution_never_calls_the_executor(self, isolated, monkeypatch):
        """The gate sits immediately before the executor, not only at the top."""
        called = False

        async def fake_run(plan_step, task_id=""):
            nonlocal called
            called = True
            return FakeOutcome()

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", fake_run)

        engine = WorkflowEngine()
        workflow = flow(step("a"))
        execution, error = engine.start(workflow, dry_run=True)
        assert not error
        await engine.run(workflow, execution)

        assert called is False
        assert execution.state is ExecutionState.COMPLETED
        assert all(r.skipped for r in execution.completed_steps)


class TestExecution:
    async def test_a_simple_workflow_runs_to_completion(self, isolated, monkeypatch):
        from agent import executor as executor_module

        monkeypatch.setattr(
            executor_module.executor, "run",
            lambda plan_step, task_id="": _async(FakeOutcome()),
        )
        engine = WorkflowEngine()
        workflow = flow(step("a"), step("b", depends_on=["a"]))
        execution, error = engine.start(workflow)
        assert not error
        await engine.run(workflow, execution)

        assert execution.state is ExecutionState.COMPLETED
        assert execution.completed_ids == {"a", "b"}

    async def test_an_invalid_workflow_never_starts(self, isolated):
        execution, error = WorkflowEngine().start(flow(step("a", action="run_shell")))
        assert execution.state is ExecutionState.FAILED
        assert "invalid" in error

    async def test_unapproved_permissions_block_the_start(self, isolated):
        workflow = flow(step("a", permissions=[Permission.FILESYSTEM_WRITE]))
        execution, error = WorkflowEngine().start(workflow)
        assert execution.state is ExecutionState.WAITING_FOR_PERMISSION
        assert "permission" in error

    async def test_approved_permissions_allow_the_start(self, isolated):
        workflow = flow(step("a", permissions=[Permission.FILESYSTEM_WRITE]))
        workflow.approved_permissions = [Permission.FILESYSTEM_WRITE]
        execution, error = WorkflowEngine().start(workflow)
        assert not error
        assert execution.state is ExecutionState.READY

    async def test_a_failing_step_fails_the_run(self, isolated, monkeypatch):
        from agent import executor as executor_module

        monkeypatch.setattr(
            executor_module.executor, "run",
            lambda plan_step, task_id="": _async(FakeOutcome(success=False, error="boom")),
        )
        engine = WorkflowEngine()
        workflow = flow(step("a"))
        execution, _ = engine.start(workflow)
        await engine.run(workflow, execution)
        assert execution.state is ExecutionState.FAILED

    async def test_an_optional_step_failing_does_not_fail_the_run(self, isolated, monkeypatch):
        from agent import executor as executor_module

        monkeypatch.setattr(
            executor_module.executor, "run",
            lambda plan_step, task_id="": _async(FakeOutcome(success=False, error="boom")),
        )
        engine = WorkflowEngine()
        workflow = flow(step("a", optional=True))
        execution, _ = engine.start(workflow)
        await engine.run(workflow, execution)
        assert execution.state is ExecutionState.COMPLETED

    async def test_a_refusal_is_never_retried(self, isolated, monkeypatch):
        """Retrying a policy block unattended is grinding at the security layer."""
        calls = 0

        async def fake_run(plan_step, task_id=""):
            nonlocal calls
            calls += 1
            return FakeOutcome(success=False, error="blocked", policy_blocked=True)

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", fake_run)

        engine = WorkflowEngine()
        workflow = flow(step("a", retry=RetryPolicy(max_attempts=3)))
        execution, _ = engine.start(workflow)
        await engine.run(workflow, execution)

        assert calls == 1
        assert execution.state is ExecutionState.FAILED

    async def test_a_transient_failure_is_retried(self, isolated, monkeypatch):
        calls = 0

        async def fake_run(plan_step, task_id=""):
            nonlocal calls
            calls += 1
            return FakeOutcome(success=calls >= 2, error="" if calls >= 2 else "transient")

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", fake_run)

        engine = WorkflowEngine()
        workflow = flow(step("a", retry=RetryPolicy(max_attempts=3)))
        execution, _ = engine.start(workflow)
        await engine.run(workflow, execution)

        assert calls == 2
        assert execution.state is ExecutionState.COMPLETED

    async def test_cancellation_takes_effect_at_a_step_boundary(self, isolated, monkeypatch):
        from agent import executor as executor_module

        monkeypatch.setattr(
            executor_module.executor, "run",
            lambda plan_step, task_id="": _async(FakeOutcome()),
        )
        engine = WorkflowEngine()
        workflow = flow(step("a"), step("b", depends_on=["a"]), step("c", depends_on=["b"]))
        execution, _ = engine.start(workflow)
        await engine.run(workflow, execution, cancelled=lambda: len(execution.completed_ids) >= 1)

        assert execution.state is ExecutionState.CANCELLED
        assert len(execution.completed_ids) == 1

    async def test_a_resumed_run_does_not_repeat_settled_steps(self, isolated, monkeypatch):
        calls: list[str] = []

        async def fake_run(plan_step, task_id=""):
            calls.append(plan_step.tool)
            return FakeOutcome()

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", fake_run)

        engine = WorkflowEngine()
        workflow = flow(step("a"), step("b", depends_on=["a"]))
        execution, _ = engine.start(workflow)
        execution.record(StepResult(step_id="a", success=True))
        await engine.run(workflow, execution)

        assert len(calls) == 1  # only 'b'
        assert execution.state is ExecutionState.COMPLETED


class TestApproval:
    async def test_an_approval_step_pauses_the_run(self, isolated):
        engine = WorkflowEngine()
        workflow = flow(
            WorkflowStep(step_id="ask", kind=StepKind.APPROVAL, description="confirm",
                         approval_prompt="Send it?")
        )
        execution, _ = engine.start(workflow)
        await engine.run(workflow, execution)

        assert execution.state is ExecutionState.WAITING_FOR_APPROVAL
        assert execution.pending_approval == "Send it?"

    async def test_denying_approval_fails_the_run(self, isolated):
        engine = WorkflowEngine()
        workflow = flow(
            WorkflowStep(step_id="ask", kind=StepKind.APPROVAL, description="c",
                         approval_prompt="Send it?")
        )
        execution, _ = engine.start(workflow)
        await engine.run(workflow, execution)
        handled, verdict = await engine.approve(execution, False)
        assert handled and verdict == "denied"
        assert execution.state is ExecutionState.FAILED

    async def test_granting_approval_resumes_the_run(self, isolated, monkeypatch):
        from agent import executor as executor_module

        monkeypatch.setattr(
            executor_module.executor, "run",
            lambda plan_step, task_id="": _async(FakeOutcome()),
        )
        engine = WorkflowEngine()
        workflow = flow(
            WorkflowStep(step_id="ask", kind=StepKind.APPROVAL, description="c",
                         approval_prompt="Send it?"),
            step("send", depends_on=["ask"]),
        )
        execution, _ = engine.start(workflow)
        await engine.run(workflow, execution)
        await engine.approve(execution, True)
        await engine.run(workflow, execution)

        assert execution.state is ExecutionState.COMPLETED
        assert execution.completed_ids == {"ask", "send"}

    async def test_approving_a_run_that_is_not_waiting_is_refused(self, isolated):
        execution = WorkflowExecution(workflow_id="wf")
        handled, reason = await WorkflowEngine().approve(execution, True)
        assert not handled
        assert "not waiting" in reason


class TestConditions:
    async def test_a_precondition_that_fails_skips_the_step(self, isolated, monkeypatch):
        called = False

        async def fake_run(plan_step, task_id=""):
            nonlocal called
            called = True
            return FakeOutcome()

        from agent import executor as executor_module

        monkeypatch.setattr(executor_module.executor, "run", fake_run)

        engine = WorkflowEngine()
        workflow = flow(
            step("a", preconditions=[
                Condition(check=ConditionCheck.FILE_EXISTS, subject="Z:/definitely/absent.txt")
            ])
        )
        execution, _ = engine.start(workflow)
        await engine.run(workflow, execution)

        assert called is False
        assert execution.state is ExecutionState.COMPLETED
        assert execution.completed_steps[0].skipped

    async def test_previous_step_condition_reads_real_results(self, isolated):
        execution = WorkflowExecution(workflow_id="wf")
        execution.record(StepResult(step_id="a", success=True))

        holds, _ = await evaluate_condition(
            Condition(check=ConditionCheck.PREVIOUS_STEP_SUCCEEDED, subject="a"), execution
        )
        assert holds

        holds, detail = await evaluate_condition(
            Condition(check=ConditionCheck.PREVIOUS_STEP_SUCCEEDED, subject="never_ran"), execution
        )
        assert not holds
        assert "has not run" in detail

    async def test_negation_inverts_the_result(self, isolated):
        execution = WorkflowExecution(workflow_id="wf")
        execution.record(StepResult(step_id="a", success=True))
        holds, detail = await evaluate_condition(
            Condition(check=ConditionCheck.PREVIOUS_STEP_SUCCEEDED, subject="a", negate=True),
            execution,
        )
        assert not holds
        assert detail.startswith("not (")

    async def test_an_unevaluable_condition_is_false_not_a_crash(self, isolated):
        holds, detail = await evaluate_condition(
            Condition(check=ConditionCheck.FILE_EXISTS, subject="\x00invalid"),
            WorkflowExecution(workflow_id="wf"),
        )
        assert not holds
        assert detail


async def _async(value):
    """Wrap a value as an awaitable, for monkeypatched executors."""
    return value
