"""Phase 12 triggers, scheduling and concurrency: steps 5, 6, 7, 22, 23, 30, 40.

Three refusals carry this file.

**Only registered workflows respond.** A trigger that fires for a workflow the
user never enabled is the difference between automation and malware.

**A missed schedule is skipped, not fired late.** The alternative — catching up
on everything that came due overnight — means opening your laptop to six
workflows fighting over the desktop.

**Two runs cannot share the foreground.** A wave says steps have no declared
dependency; it does not say they can both have the keyboard.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

import app.config as config_module
from workflows.concurrency import (
    Disposition,
    ResourceKind,
    check as check_conflicts,
    compare,
    resources_of,
    step_resources,
)
from workflows.engine import parallel_batches, resolve_loop_items
from workflows.models import (
    ScheduleKind,
    StepKind,
    Trigger,
    TriggerType,
    Workflow,
    WorkflowExecution,
    WorkflowStatus,
    WorkflowStep,
)
from workflows.scheduler import GRACE_SECONDS, WorkflowScheduler, next_occurrence
from workflows.triggers import TriggerEvent, TriggerRouter, matches


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    return tmp_path


def step(step_id: str, action: str = "take_screenshot", **kwargs) -> WorkflowStep:
    base = {"description": f"do {step_id}", "parameters": {}}
    base.update(kwargs)
    return WorkflowStep(step_id=step_id, action=action, **base)


def flow(*steps: WorkflowStep, **kwargs) -> Workflow:
    kwargs.setdefault("name", "Test")
    return Workflow(steps=list(steps), **kwargs)


# ---------------------------------------------------------------------------
# Trigger matching (steps 5, 7)
# ---------------------------------------------------------------------------


class TestTriggerMatching:
    def test_a_file_trigger_matches_its_extension(self):
        trigger = Trigger(type=TriggerType.FILE_EVENT, extensions=["csv"])
        event = TriggerEvent(type=TriggerType.FILE_EVENT, subject="x.csv", extension="csv")
        ok, _ = matches(trigger, event)
        assert ok

    def test_a_file_trigger_ignores_other_extensions(self):
        trigger = Trigger(type=TriggerType.FILE_EVENT, extensions=["csv"])
        event = TriggerEvent(type=TriggerType.FILE_EVENT, subject="x.exe", extension="exe")
        ok, reason = matches(trigger, event)
        assert not ok
        assert ".csv" in reason, "a near miss must say why, or it cannot be debugged"

    def test_a_trigger_never_matches_a_different_event_type(self):
        trigger = Trigger(type=TriggerType.FILE_EVENT, extensions=["csv"])
        event = TriggerEvent(type=TriggerType.APPLICATION_EVENT, subject="chrome")
        assert not matches(trigger, event)[0]

    def test_an_application_trigger_matches_regardless_of_the_exe_suffix(self):
        trigger = Trigger(type=TriggerType.APPLICATION_EVENT, application="chrome.exe")
        event = TriggerEvent(type=TriggerType.APPLICATION_EVENT, subject="chrome")
        assert matches(trigger, event)[0]

    def test_an_application_trigger_with_no_application_matches_nothing(self):
        """Otherwise it would fire for every process on the machine."""
        trigger = Trigger(type=TriggerType.APPLICATION_EVENT, application="")
        event = TriggerEvent(type=TriggerType.APPLICATION_EVENT, subject="chrome")
        assert not matches(trigger, event)[0]

    def test_a_named_task_trigger_only_matches_that_task(self):
        trigger = Trigger(type=TriggerType.TASK_COMPLETED, event_name="task_1")
        assert matches(trigger, TriggerEvent(TriggerType.TASK_COMPLETED, subject="task_1"))[0]
        assert not matches(trigger, TriggerEvent(TriggerType.TASK_COMPLETED, subject="task_2"))[0]

    def test_a_user_command_trigger_needs_a_phrase(self):
        trigger = Trigger(type=TriggerType.USER_COMMAND, event_name="")
        assert not matches(trigger, TriggerEvent(TriggerType.USER_COMMAND, subject="anything"))[0]

    def test_schedule_triggers_are_not_matched_here(self):
        """The scheduler owns the clock; two answers to 'is it due' is one too many."""
        trigger = Trigger(type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.DAILY, at="09:00")
        ok, reason = matches(trigger, TriggerEvent(TriggerType.SCHEDULE))
        assert not ok
        assert "scheduler" in reason

    def test_a_file_trigger_outside_its_path_prefix_does_not_match(self):
        trigger = Trigger(
            type=TriggerType.FILE_EVENT, extensions=["csv"], path_prefix="downloads"
        )
        event = TriggerEvent(
            type=TriggerType.FILE_EVENT, subject="C:/Windows/system32/x.csv", extension="csv"
        )
        assert not matches(trigger, event)[0]

    def test_an_unwatchable_path_prefix_never_matches(self):
        """A trigger must not be a way to watch somewhere a read would be refused."""
        trigger = Trigger(
            type=TriggerType.FILE_EVENT, extensions=["csv"], path_prefix="C:/Windows"
        )
        event = TriggerEvent(type=TriggerType.FILE_EVENT, subject="x.csv", extension="csv")
        assert not matches(trigger, event)[0]


class TestTriggerRegistration:
    def test_only_enabled_workflows_register(self):
        router = TriggerRouter()
        workflow = flow(step("a"), trigger=Trigger(type=TriggerType.FILE_EVENT))
        workflow.status = WorkflowStatus.DRAFT
        assert not router.register(workflow)

        workflow.status = WorkflowStatus.ENABLED
        assert router.register(workflow)

    def test_manual_workflows_need_no_listener(self):
        router = TriggerRouter()
        workflow = flow(step("a"), trigger=Trigger(type=TriggerType.MANUAL))
        workflow.status = WorkflowStatus.ENABLED
        assert not router.register(workflow)

    async def test_an_unregistered_workflow_never_fires(self):
        router = TriggerRouter()
        fired = await router.dispatch(
            TriggerEvent(TriggerType.FILE_EVENT, subject="x.csv", extension="csv")
        )
        assert fired == []

    async def test_dispatch_reaches_the_handler(self):
        router = TriggerRouter()
        seen = []

        async def handler(workflow_id, event, reason):
            seen.append((workflow_id, reason))

        router.set_handler(handler)
        workflow = flow(
            step("a"), trigger=Trigger(type=TriggerType.FILE_EVENT, extensions=["csv"])
        )
        workflow.status = WorkflowStatus.ENABLED
        router.register(workflow)

        fired = await router.dispatch(
            TriggerEvent(TriggerType.FILE_EVENT, subject="x.csv", extension="csv")
        )
        assert fired == [workflow.workflow_id]
        assert len(seen) == 1

    async def test_a_failing_handler_does_not_stop_the_watcher(self):
        router = TriggerRouter()

        async def handler(workflow_id, event, reason):
            raise RuntimeError("boom")

        router.set_handler(handler)
        workflow = flow(
            step("a"), trigger=Trigger(type=TriggerType.FILE_EVENT, extensions=["csv"])
        )
        workflow.status = WorkflowStatus.ENABLED
        router.register(workflow)

        fired = await router.dispatch(
            TriggerEvent(TriggerType.FILE_EVENT, subject="x.csv", extension="csv")
        )
        assert fired == [workflow.workflow_id]  # reported despite the handler failing

    def test_unregistering_stops_the_listener(self):
        router = TriggerRouter()
        workflow = flow(
            step("a"), trigger=Trigger(type=TriggerType.FILE_EVENT, extensions=["csv"])
        )
        workflow.status = WorkflowStatus.ENABLED
        router.register(workflow)
        router.unregister(workflow.workflow_id)
        assert router.registrations == []


# ---------------------------------------------------------------------------
# Scheduling (step 6)
# ---------------------------------------------------------------------------


class TestNextOccurrence:
    def test_a_daily_schedule_rolls_to_tomorrow_when_today_has_passed(self):
        now = datetime(2026, 8, 17, 10, 0).astimezone()
        trigger = Trigger(type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.DAILY, at="09:00")
        assert next_occurrence(trigger, after=now).day == 18

    def test_a_daily_schedule_stays_today_when_it_is_still_ahead(self):
        now = datetime(2026, 8, 17, 8, 0).astimezone()
        trigger = Trigger(type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.DAILY, at="09:00")
        assert next_occurrence(trigger, after=now).day == 17

    def test_a_weekday_schedule_skips_the_weekend(self):
        friday = datetime(2026, 8, 21, 10, 0).astimezone()
        assert friday.weekday() == 4
        trigger = Trigger(
            type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.WEEKDAYS, at="09:00"
        )
        assert next_occurrence(trigger, after=friday).weekday() == 0  # Monday

    def test_a_weekly_schedule_lands_on_its_weekday(self):
        now = datetime(2026, 8, 17, 10, 0).astimezone()
        trigger = Trigger(
            type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.WEEKLY, at="09:00", weekday=2
        )
        assert next_occurrence(trigger, after=now).weekday() == 2

    def test_an_interval_schedule_has_a_floor(self):
        now = datetime(2026, 8, 17, 10, 0).astimezone()
        trigger = Trigger(
            type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.INTERVAL, interval_seconds=1
        )
        assert (next_occurrence(trigger, after=now) - now).total_seconds() >= 60

    def test_a_schedule_with_no_time_has_no_occurrence(self):
        trigger = Trigger(type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.DAILY, at="")
        assert next_occurrence(trigger, after=datetime.now().astimezone()) is None

    def test_a_nonsense_time_has_no_occurrence(self):
        trigger = Trigger(type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.DAILY, at="25:99")
        assert next_occurrence(trigger, after=datetime.now().astimezone()) is None

    def test_a_manual_trigger_is_never_scheduled(self):
        assert next_occurrence(Trigger(type=TriggerType.MANUAL), after=datetime.now().astimezone()) is None


class TestScheduler:
    def _enabled(self, at="09:00", kind=ScheduleKind.DAILY) -> Workflow:
        workflow = flow(
            step("a"), trigger=Trigger(type=TriggerType.SCHEDULE, schedule_kind=kind, at=at)
        )
        workflow.status = WorkflowStatus.ENABLED
        return workflow

    def test_scheduling_persists_to_disk(self, isolated):
        scheduler = WorkflowScheduler()
        scheduler.schedule(self._enabled())
        assert scheduler.path.is_file()

    def test_schedules_survive_a_restart(self, isolated):
        """Step 6's explicit requirement: not an in-memory-only scheduler."""
        first = WorkflowScheduler()
        workflow = self._enabled()
        first.schedule(workflow)

        second = WorkflowScheduler()
        assert second.load() == 1
        assert second.snapshot()[0]["workflow_id"] == workflow.workflow_id

    def test_a_tampered_schedule_file_schedules_nothing(self, isolated):
        import json

        scheduler = WorkflowScheduler()
        scheduler.schedule(self._enabled())

        payload = json.loads(scheduler.path.read_text(encoding="utf-8"))
        payload["schedules"][0]["next_run"] = "1999-01-01T00:00:00"
        scheduler.path.write_text(json.dumps(payload), encoding="utf-8")

        assert WorkflowScheduler().load() == 0

    def test_a_disabled_workflow_is_not_scheduled(self, isolated):
        scheduler = WorkflowScheduler()
        workflow = self._enabled()
        workflow.status = WorkflowStatus.DRAFT
        assert scheduler.schedule(workflow) is None

    def test_a_due_schedule_is_returned(self, isolated):
        scheduler = WorkflowScheduler()
        workflow = self._enabled()
        entry = scheduler.schedule(workflow)

        just_after = datetime.fromisoformat(entry.next_run) + timedelta(seconds=5)
        assert [e.workflow_id for e in scheduler.due(now=just_after)] == [workflow.workflow_id]

    def test_a_missed_occurrence_is_skipped_not_fired(self, isolated):
        """Opening a laptop must not start every workflow that came due overnight."""
        scheduler = WorkflowScheduler()
        workflow = self._enabled()
        entry = scheduler.schedule(workflow)

        much_later = datetime.fromisoformat(entry.next_run) + timedelta(
            seconds=GRACE_SECONDS + 600
        )
        assert scheduler.due(now=much_later) == []

    def test_a_missed_occurrence_is_reported(self, isolated):
        scheduler = WorkflowScheduler()
        entry = scheduler.schedule(self._enabled())
        much_later = datetime.fromisoformat(entry.next_run) + timedelta(
            seconds=GRACE_SECONDS + 600
        )
        scheduler.due(now=much_later)

        missed = scheduler.missed()
        assert len(missed) == 1
        assert missed[0]["late_seconds"] > GRACE_SECONDS

    def test_a_due_schedule_rolls_forward(self, isolated):
        scheduler = WorkflowScheduler()
        workflow = self._enabled()
        entry = scheduler.schedule(workflow)
        first = entry.next_run

        scheduler.due(now=datetime.fromisoformat(first) + timedelta(seconds=5))
        assert scheduler.snapshot()[0]["next_run"] != first

    def test_a_once_schedule_does_not_repeat(self, isolated):
        scheduler = WorkflowScheduler()
        entry = scheduler.schedule(self._enabled(kind=ScheduleKind.ONCE))
        scheduler.due(now=datetime.fromisoformat(entry.next_run) + timedelta(seconds=5))

        row = scheduler.snapshot()[0]
        assert row["next_run"] == "" and row["active"] is False

    def test_deactivating_keeps_the_history(self, isolated):
        scheduler = WorkflowScheduler()
        workflow = self._enabled()
        scheduler.schedule(workflow)
        scheduler.record_result(workflow.workflow_id, "completed")
        scheduler.deactivate(workflow.workflow_id)

        row = scheduler.snapshot()[0]
        assert row["active"] is False
        assert row["last_result"] == "completed"

    async def test_a_tick_with_no_runner_does_not_raise(self, isolated):
        scheduler = WorkflowScheduler()
        entry = scheduler.schedule(self._enabled())
        started = await scheduler.tick(
            now=datetime.fromisoformat(entry.next_run) + timedelta(seconds=5)
        )
        assert started  # reported as due even with nothing attached to run it


# ---------------------------------------------------------------------------
# Concurrency (step 40)
# ---------------------------------------------------------------------------


class TestConflicts:
    def test_two_desktop_workflows_conflict(self):
        a = flow(step("a", action="open_application", parameters={"name": "chrome"}), name="A")
        b = flow(step("b", action="open_application", parameters={"name": "code"}), name="B")
        report = compare(a, b)
        assert not report.clear
        assert report.disposition is Disposition.QUEUE

    def test_overlapping_file_writes_are_blocked(self):
        a = flow(
            step("a", action="write_file",
                 parameters={"path": "documents/x.md", "content": "hi"}), name="A"
        )
        b = flow(
            step("b", action="write_file",
                 parameters={"path": "documents", "content": "hi"}), name="B"
        )
        assert compare(a, b).disposition is Disposition.BLOCK

    def test_two_readers_do_not_conflict(self):
        a = flow(step("a", action="read_file", parameters={"path": "documents/x.md"}), name="A")
        b = flow(step("b", action="read_file", parameters={"path": "documents/x.md"}), name="B")
        assert compare(a, b).clear

    def test_a_workflow_conflicts_with_itself(self):
        workflow = flow(step("a"), name="A")
        report = check_conflicts(workflow, [workflow])
        assert report.disposition is Disposition.BLOCK
        assert "already running" in report.summary()

    def test_read_only_workflows_are_clear(self):
        a = flow(step("a", action="get_system_info"), name="A")
        b = flow(step("b", action="list_processes"), name="B")
        assert check_conflicts(a, [b]).clear

    def test_resources_are_derived_from_the_registry(self):
        resources = step_resources(
            step("a", action="delete_file", parameters={"path": "documents/x.txt"})
        )
        assert any(r.kind is ResourceKind.FILE and r.write for r in resources)

    def test_a_structural_step_claims_nothing(self):
        assert step_resources(WorkflowStep(step_id="a", kind=StepKind.APPROVAL)) == []

    def test_a_workflow_declaring_desktop_control_claims_the_desktop(self):
        workflow = flow(step("a", action="press_hotkey", parameters={"keys": ["ctrl", "c"]}))
        from workflows.toolmap import apply_contract

        apply_contract(workflow.steps[0])
        assert any(r.kind is ResourceKind.DESKTOP for r in resources_of(workflow))


# ---------------------------------------------------------------------------
# Parallelism (step 22)
# ---------------------------------------------------------------------------


class TestParallelBatches:
    def test_two_desktop_steps_do_not_share_a_batch(self):
        """A wave means no dependency. It does not mean they can share a keyboard."""
        from workflows.toolmap import apply_contract

        steps = [
            apply_contract(step("a", action="open_application", parameters={"name": "chrome"})),
            apply_contract(step("b", action="open_application", parameters={"name": "code"})),
        ]
        batches = parallel_batches(steps, max_parallel=4)
        assert all(len(b) == 1 for b in batches)

    def test_independent_read_only_steps_share_a_batch(self):
        steps = [step("a", action="get_system_info"), step("b", action="list_processes")]
        assert len(parallel_batches(steps, max_parallel=4)) == 1

    def test_max_parallel_is_respected(self):
        steps = [step(f"s{i}", action="get_system_info") for i in range(6)]
        batches = parallel_batches(steps, max_parallel=2)
        assert all(len(b) <= 2 for b in batches)

    def test_an_empty_wave_produces_no_batches(self):
        assert parallel_batches([], max_parallel=4) == []


# ---------------------------------------------------------------------------
# Loops (step 23)
# ---------------------------------------------------------------------------


class TestLoopSources:
    async def test_a_loop_over_a_context_list_is_bounded(self):
        execution = WorkflowExecution(workflow_id="wf")
        execution.context["files"] = [f"f{i}" for i in range(50)]
        loop = WorkflowStep(
            step_id="loop", kind=StepKind.LOOP, loop_over="context:files", max_iterations=5
        )
        assert len(await resolve_loop_items(loop, execution)) == 5

    async def test_a_loop_over_a_missing_context_key_iterates_nothing(self):
        execution = WorkflowExecution(workflow_id="wf")
        loop = WorkflowStep(step_id="loop", kind=StepKind.LOOP, loop_over="context:absent")
        assert await resolve_loop_items(loop, execution) == []

    async def test_a_loop_with_no_source_iterates_nothing(self):
        loop = WorkflowStep(step_id="loop", kind=StepKind.LOOP, loop_over="")
        assert await resolve_loop_items(loop, WorkflowExecution(workflow_id="wf")) == []

    async def test_a_loop_cannot_escape_its_location(self, isolated, test_mode):
        """`downloads/../../Windows` must not become a directory listing."""
        loop = WorkflowStep(
            step_id="loop", kind=StepKind.LOOP, loop_over="downloads/../../Windows"
        )
        assert await resolve_loop_items(loop, WorkflowExecution(workflow_id="wf")) == []

    async def test_the_hard_iteration_ceiling_cannot_be_raised(self):
        execution = WorkflowExecution(workflow_id="wf")
        execution.context["files"] = [f"f{i}" for i in range(500)]
        loop = WorkflowStep(
            step_id="loop", kind=StepKind.LOOP, loop_over="context:files", max_iterations=9999
        )
        from workflows.models import MAX_LOOP_ITERATIONS

        assert len(await resolve_loop_items(loop, execution)) == MAX_LOOP_ITERATIONS
