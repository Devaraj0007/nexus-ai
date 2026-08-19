"""Agent runtime: graph wiring, state transitions, loop bounds, cancellation."""

from __future__ import annotations

import asyncio

from agent.events import Event, bus
from agent.graph import AgentRuntime, build_graph, runtime
from agent.nodes import (
    route_after_execute,
    route_after_plan,
    route_after_recover,
    route_after_select,
)
from agent.state import AgentState, TaskStatus
from ai.schemas import PlanStep
from app.config import settings


class TestGraphShape:
    def test_graph_compiles(self):
        assert build_graph() is not None

    def test_runtime_starts_idle(self):
        assert AgentRuntime().active_task_id is None


class TestRouting:
    def test_failed_plan_goes_straight_to_finalise(self):
        state: AgentState = {"status": TaskStatus.FAILED.value}
        assert route_after_plan(state) == "finalise"

    def test_valid_plan_proceeds_to_execution(self):
        state: AgentState = {"status": TaskStatus.EXECUTING.value}
        assert route_after_plan(state) == "select_tool"

    def test_cancellation_short_circuits_everywhere(self):
        state: AgentState = {"cancelled": True, "status": TaskStatus.EXECUTING.value}
        assert route_after_plan(state) == "finalise"
        assert route_after_select(state) == "finalise"
        assert route_after_execute(state) == "finalise"
        assert route_after_recover(state) == "finalise"

    def test_recovering_status_routes_to_recover(self):
        state: AgentState = {"status": TaskStatus.RECOVERING.value, "recovery_attempts": 0}
        assert route_after_execute(state) == "recover"

    def test_recovery_budget_is_enforced(self):
        state: AgentState = {
            "status": TaskStatus.RECOVERING.value,
            "recovery_attempts": settings.max_recovery_attempts,
        }
        assert route_after_execute(state) == "finalise"

    def test_iteration_cap_stops_the_loop(self):
        state: AgentState = {
            "status": TaskStatus.EXECUTING.value,
            "plan": [{"tool": "take_screenshot"}] * 5,
            "step_index": 0,
            "iterations": settings.max_graph_iterations + 1,
        }
        assert route_after_execute(state) == "finalise"

    def test_finished_plan_finalises(self):
        state: AgentState = {
            "status": TaskStatus.EXECUTING.value,
            "plan": [{"tool": "take_screenshot"}],
            "step_index": 1,
            "iterations": 1,
        }
        assert route_after_execute(state) == "finalise"

    def test_awaiting_user_finalises_after_recovery(self):
        assert route_after_recover({"status": TaskStatus.AWAITING_USER.value}) == "finalise"


class TestEndToEnd:
    async def test_fast_path_task_completes(self):
        record = await runtime.run_sync("take a screenshot")
        assert record.status is TaskStatus.COMPLETED
        assert len(record.steps) == 1
        assert record.steps[0].tool == "take_screenshot"
        assert record.steps[0].success is True

    async def test_verification_runs_for_every_step(self):
        record = await runtime.run_sync("show me cpu and memory")
        assert record.status is TaskStatus.COMPLETED
        assert record.steps[0].verification.get("verdict") in {"pass", "uncertain"}

    async def test_events_are_emitted_in_order(self):
        seen: list[str] = []

        async def collect(frame):
            seen.append(frame["type"])

        unsubscribe = bus.subscribe(collect)
        try:
            await runtime.run_sync("take a screenshot")
        finally:
            unsubscribe()

        for expected in [
            Event.AGENT_STARTED.value,
            Event.PLAN_CREATED.value,
            Event.SECURITY_CHECK.value,
            Event.ACTION_STARTED.value,
            Event.VERIFICATION_COMPLETED.value,
            Event.TASK_COMPLETED.value,
        ]:
            assert expected in seen, f"missing event {expected}"

        assert seen.index(Event.PLAN_CREATED.value) < seen.index(Event.ACTION_STARTED.value)
        assert seen.index(Event.ACTION_STARTED.value) < seen.index(Event.TASK_COMPLETED.value)

    async def test_task_is_recorded_in_history(self):
        record = await runtime.run_sync("take a screenshot")
        rows = runtime.list_tasks(20)
        assert any(r["task_id"] == record.task_id for r in rows)

    async def test_empty_command_fails_cleanly(self):
        record = await runtime.run_sync("   ")
        assert record.status is TaskStatus.FAILED
        assert record.error

    async def test_second_task_is_queued_not_refused(self):
        """Phase 7 replaced the flat refusal with a queue.

        The safety property is unchanged — one task drives the desktop at a
        time — but a request arriving during that task now waits its turn
        instead of being thrown away.
        """
        first = asyncio.create_task(runtime.run_sync("take a screenshot"))
        await asyncio.sleep(0.05)
        try:
            second = await runtime.submit("take a screenshot")
            assert second.status is TaskStatus.QUEUED
            assert runtime.active_task_id != second.task_id
        finally:
            await first
            await runtime.wait_for(second.task_id, timeout=30)

        assert runtime.get(second.task_id).status is TaskStatus.COMPLETED

    async def test_only_one_task_runs_at_a_time(self):
        ids = [(await runtime.submit("take a screenshot")).task_id for _ in range(3)]
        await asyncio.sleep(0.1)
        running = [t for t in ids if runtime.active_task_id == t]
        assert len(running) <= 1
        for task_id in ids:
            await runtime.wait_for(task_id, timeout=60)


class TestCancellation:
    async def test_cancel_returns_system_to_idle(self):
        record = await runtime.submit("take a screenshot")
        cancelled = await runtime.cancel(record.task_id)
        assert cancelled is True

        await asyncio.sleep(0.4)
        assert runtime.active_task_id is None

        stored = runtime.get(record.task_id)
        status = stored.status.value if hasattr(stored, "status") else stored["status"]
        assert status in {"cancelled", "completed"}

    async def test_cancelling_an_unknown_task_is_false(self):
        assert await runtime.cancel("no-such-task") is False


class TestStepExecutor:
    async def test_policy_block_is_reported_not_raised(self):
        from agent.executor import executor

        outcome = await executor.run(
            PlanStep(tool="delete_file", parameters={"path": r"C:\Windows\System32"}),
            task_id="test-block",
        )
        assert outcome.success is False
        assert outcome.policy_blocked is True

    async def test_unknown_tool_is_reported_not_raised(self):
        from agent.executor import executor

        outcome = await executor.run(
            PlanStep(tool="totally_made_up_tool", parameters={}), task_id="test-unknown"
        )
        assert outcome.success is False
        assert outcome.policy_blocked is True


class TestRecoveryGuards:
    async def test_policy_block_never_becomes_a_workaround(self):
        from agent.executor import StepOutcome
        from agent.recovery import recovery_engine
        from ai.schemas import RecoveryStrategy

        result = await recovery_engine.handle(
            task_id="t",
            goal="delete a protected file",
            step=PlanStep(tool="delete_file", parameters={"path": r"C:\Windows"}),
            outcome=StepOutcome(success=False, error="protected location", policy_blocked=True),
            attempt=0,
        )
        assert result.strategy in {RecoveryStrategy.ASK_USER, RecoveryStrategy.ABORT}
        assert result.steps == []

    async def test_denied_permission_aborts(self):
        from agent.executor import StepOutcome
        from agent.recovery import recovery_engine
        from ai.schemas import RecoveryStrategy

        result = await recovery_engine.handle(
            task_id="t",
            goal="delete a file",
            step=PlanStep(tool="delete_file", parameters={"path": "x"}),
            outcome=StepOutcome(success=False, error="denied", permission_denied=True),
            attempt=0,
        )
        assert result.strategy is RecoveryStrategy.ABORT

    async def test_hijack_asks_the_user(self):
        from agent.executor import StepOutcome
        from agent.recovery import recovery_engine
        from ai.schemas import RecoveryStrategy

        result = await recovery_engine.handle(
            task_id="t",
            goal="type into notepad",
            step=PlanStep(tool="type_text", parameters={"text": "x"}),
            outcome=StepOutcome(
                success=False, error="foreground changed from Notepad to Chrome", hijacked=True
            ),
            attempt=0,
        )
        assert result.strategy is RecoveryStrategy.ASK_USER
        assert "window changed" in result.question.lower()
