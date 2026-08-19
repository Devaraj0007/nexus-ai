"""Phase 14 end-to-end: two-device lifecycle, multi-device workflow, disconnect
and recovery (steps 38, 39, 40).

These drive the whole stack unmocked above the socket — real signing, the real
replay guard, a real second `DeviceWorker` with its own credential store, the
real `agent.executor`, the real policy engine, the real verifier, and the real
workflow engine. Files are actually created on disk by "the other device" and
the assertions read them back.

The one thing they are not is two physical computers. `tests/phase14_harness.py`
states exactly what that costs; the short version is that TLS, real packet loss
and two divergent policy configurations are out of scope for an automated suite
and are the manual half of this phase's verification.
"""

from __future__ import annotations

import pytest

from distributed.models import DeviceError, DeviceStatus, RemoteTaskStatus, ResourceRef
from tests.phase14_harness import auto_approve, build_fleet, teardown_fleet


@pytest.fixture
async def fleet(tmp_path, monkeypatch):
    built = await build_fleet(tmp_path, monkeypatch)
    yield built
    teardown_fleet()


@pytest.fixture
async def two_workers(tmp_path, monkeypatch):
    built = await build_fleet(
        tmp_path, monkeypatch, extra_devices=("device-b", "device-c")
    )
    yield built
    teardown_fleet()


def sandbox_path(name: str):
    from automation.filesystem import named_location

    return named_location("sandbox") / name


# ---------------------------------------------------------------------------
# Step 38: the two-device lifecycle
# ---------------------------------------------------------------------------


class TestTwoDeviceLifecycle:
    @pytest.mark.asyncio
    async def test_the_whole_lifecycle_from_dispatch_to_verified_result(
        self, fleet, monkeypatch
    ):
        """A → send task → B executes → B verifies → result returns to A.

        The folder is created by the executor running under device B's worker,
        and the assertion at the end reads the real filesystem — so this is not
        a test of message plumbing with a stubbed effect.
        """
        from distributed.dispatch import dispatcher
        from distributed.store import tasks as task_store

        asked = auto_approve(monkeypatch)

        task = await dispatcher.create(
            target_device="device-b",
            tool="create_folder",
            parameters={"name": "remote-run", "location": "sandbox"},
        )
        assert task.status is RemoteTaskStatus.QUEUED

        result = await dispatcher.dispatch(task)

        assert result.dispatched, result.reason
        assert result.task.status is RemoteTaskStatus.COMPLETED
        assert result.task.error == ""

        # The user was asked before anything crossed the boundary (step 20).
        assert len(asked) == 1

        # The device's own verification came back with the result (step 16).
        assert result.task.verification.status in {"PASS", "UNCERTAIN", "UNKNOWN"}
        assert result.task.verification.status != "FAIL"

        # The work actually happened on the target.
        assert sandbox_path("remote-run").is_dir()

        # And it is recorded: one settled task in history, with its event trail.
        history = task_store.history(limit=10)
        assert history[-1]["task_id"] == task.task_id
        assert history[-1]["status"] == "COMPLETED"

        events = {e["event"] for e in task_store.events(task_id=task.task_id)}
        assert {"created", "dispatched", "completed"} <= events

    @pytest.mark.asyncio
    async def test_the_result_is_structured_and_carries_no_device_paths(
        self, fleet, monkeypatch
    ):
        """Step 16: a structured result, references not payloads."""
        from distributed.dispatch import dispatcher

        auto_approve(monkeypatch)
        task = await dispatcher.create(
            target_device="device-b",
            tool="create_folder",
            parameters={"name": "structured", "location": "sandbox"},
        )
        result = await dispatcher.dispatch(task)

        payload = result.task.to_dict()
        assert set(payload["verification"]) == {"status", "method", "detail"}
        assert isinstance(payload["output"], dict)
        assert isinstance(payload["artifacts"], list)
        for artifact in payload["artifacts"]:
            # A device-scoped reference, never an absolute path from over there.
            assert ":" not in artifact["reference"][1:2]
            assert artifact["device_id"]

    @pytest.mark.asyncio
    async def test_a_named_location_is_resolved_by_the_target_not_the_controller(
        self, fleet, monkeypatch
    ):
        """Step 21: the controller says "documents", the device says where that is."""
        from distributed.dispatch import dispatcher

        auto_approve(monkeypatch)
        task = await dispatcher.create(
            target_device="device-b",
            tool="list_directory",
            parameters={},
            resources={"path": ResourceRef(location="sandbox", relative="")},
        )
        result = await dispatcher.dispatch(task)

        assert result.task.status is RemoteTaskStatus.COMPLETED
        # Nothing in the task itself ever held an absolute path.
        assert "path" not in task.parameters

    @pytest.mark.asyncio
    async def test_a_remote_skill_runs_through_the_devices_own_skill_runner(
        self, fleet, monkeypatch
    ):
        """Step 13: a skill executes remotely when the device has it, granted."""
        from distributed.dispatch import dispatcher
        from skills.models import (
            Permission,
            PermissionGrant,
            SkillKind,
            SkillRecord,
            SkillStatus,
            SkillTrust,
        )
        from skills.registry import registry as skill_registry

        auto_approve(monkeypatch)
        skill_registry.register(
            SkillRecord(
                skill_id="remote-folder",
                name="Remote Folder",
                version="1.0.0",
                kind=SkillKind.DECLARATIVE,
                status=SkillStatus.ENABLED,
                trust=SkillTrust.UNTRUSTED,
                manifest={
                    "name": "remote-folder",
                    "version": "1.0.0",
                    "description": "Creates a folder",
                    "kind": "declarative",
                    "permissions": [Permission.FILESYSTEM_WRITE.value],
                    "tools": ["create_folder"],
                    "dependencies": [],
                    "nexus_version": ">=1.0",
                    "steps": [
                        {
                            "tool": "create_folder",
                            "description": "make it",
                            "output_key": "folder",
                            "parameters": {"name": "skill-made", "location": "sandbox"},
                        }
                    ],
                },
                granted=[PermissionGrant(permission=Permission.FILESYSTEM_WRITE)],
            )
        )

        try:
            task = await dispatcher.create(
                target_device="device-b", skill_id="remote-folder"
            )
            result = await dispatcher.dispatch(task)

            assert result.task.status is RemoteTaskStatus.COMPLETED, result.task.error
            assert sandbox_path("skill-made").is_dir()
        finally:
            skill_registry.unregister("remote-folder")

    @pytest.mark.asyncio
    async def test_cancelling_a_queued_task_never_reaches_the_device(self, fleet):
        from distributed.dispatch import dispatcher

        task = await dispatcher.create(
            target_device="device-b",
            tool="create_folder",
            parameters={"name": "never-made", "location": "sandbox"},
        )
        ok, message = await dispatcher.cancel(task.task_id)

        assert ok
        assert "before dispatch" in message
        assert task.status is RemoteTaskStatus.CANCELLED
        assert not sandbox_path("never-made").exists()

    @pytest.mark.asyncio
    async def test_pausing_a_running_remote_action_is_refused_honestly(self, fleet):
        """Step 25: no fake pause."""
        from distributed.dispatch import dispatcher

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "x", "location": "sandbox"},
        )
        task.status = RemoteTaskStatus.RUNNING

        ok, message = await dispatcher.pause(task.task_id)
        assert not ok
        assert "cannot be paused safely" in message or message == (
            DeviceError.PAUSE_UNSUPPORTED.value
        )

    @pytest.mark.asyncio
    async def test_pausing_before_dispatch_genuinely_pauses(self, fleet):
        from distributed.dispatch import dispatcher

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "later", "location": "sandbox"},
        )
        ok, _ = await dispatcher.pause(task.task_id)

        assert ok
        assert task.status is RemoteTaskStatus.WAITING
        assert not sandbox_path("later").exists()

    @pytest.mark.asyncio
    async def test_a_conflicting_second_task_is_refused_not_silently_run(
        self, fleet, monkeypatch
    ):
        """Step 28: never silently overwrite."""
        from distributed.dispatch import dispatcher

        auto_approve(monkeypatch)

        first = await dispatcher.create(
            target_device="device-b",
            tool="create_file",
            parameters={"name": "shared.txt", "content": "a", "location": "sandbox"},
            resources={"target": ResourceRef(location="sandbox", relative="shared.txt")},
        )
        # Hold the claim as if it were still running.
        dispatcher._claims[first.task_id] = dispatcher._claims_for(first)
        dispatcher._tasks[first.task_id] = first
        first.status = RemoteTaskStatus.RUNNING

        second = await dispatcher.create(
            target_device="device-b",
            tool="create_file",
            parameters={"name": "shared.txt", "content": "b", "location": "sandbox"},
            resources={"target": ResourceRef(location="sandbox", relative="shared.txt")},
        )
        result = await dispatcher.dispatch(second)

        assert not result.dispatched
        assert result.error_code is DeviceError.CONFLICT
        assert result.conflicts

    @pytest.mark.asyncio
    async def test_latency_is_measured_across_the_four_spans(self, fleet, monkeypatch):
        """Step 36."""
        from distributed.dispatch import dispatcher
        from distributed.observability import metrics

        metrics.clear()
        auto_approve(monkeypatch)

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "timed", "location": "sandbox"},
        )
        await dispatcher.dispatch(task)

        snapshot = metrics.snapshot()
        sample = snapshot["recent"][-1]
        assert sample["target_device"] == "device-b"
        assert sample["success"] is True
        assert sample["round_trip_ms"] >= 0
        assert sample["network_ms"] >= 0
        assert snapshot["devices"][0]["completed"] == 1
        assert snapshot["totals"]["failure_rate"] == 0.0


# ---------------------------------------------------------------------------
# Step 39: the multi-device workflow
# ---------------------------------------------------------------------------


class TestMultiDeviceWorkflow:
    @pytest.mark.asyncio
    async def test_three_steps_across_two_devices_in_dependency_order(
        self, two_workers, monkeypatch
    ):
        """A: gather → B: process → A: report.

        Step 3 depends on step 2 depends on step 1, so the wave ordering has to
        hold across the device boundary. Each step's effect is a real file, and
        the assertions check both that all three exist and that the middle one
        was produced by the remote device's own executor.
        """
        from distributed.dispatch import dispatcher
        from workflows.engine import engine
        from workflows.models import (
            ExecutionState,
            Permission,
            Workflow,
            WorkflowStep,
            WorkflowStatus,
        )

        auto_approve(monkeypatch)

        workflow = Workflow(
            name="Distributed report",
            status=WorkflowStatus.ENABLED,
            approved_permissions=[
                Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE
            ],
            steps=[
                WorkflowStep(
                    step_id="gather",
                    action="create_folder",
                    parameters={"name": "step1-gathered", "location": "sandbox"},
                    description="Device A: research",
                    permissions=[Permission.FILESYSTEM_WRITE],
                ),
                WorkflowStep(
                    step_id="process",
                    action="create_file",
                    parameters={
                        "name": "step2-processed.txt",
                        "content": "processed on the worker",
                        "location": "sandbox",
                    },
                    description="Device B: GPU processing",
                    depends_on=["gather"],
                    target_device="device-b",
                    permissions=[Permission.FILESYSTEM_WRITE],
                ),
                WorkflowStep(
                    step_id="report",
                    action="create_file",
                    parameters={
                        "name": "step3-report.txt",
                        "content": "report",
                        "location": "sandbox",
                    },
                    description="Device A: generate report",
                    depends_on=["process"],
                    permissions=[Permission.FILESYSTEM_WRITE],
                ),
            ],
        )

        execution, error = engine.start(workflow, triggered_by="test")
        assert not error, error
        execution = await engine.run(workflow, execution)

        assert execution.state is ExecutionState.COMPLETED, execution.error

        # Dependency ordering held across the boundary.
        order = [r.step_id for r in execution.completed_steps]
        assert order.index("gather") < order.index("process") < order.index("report")

        # Every step's real effect exists.
        assert sandbox_path("step1-gathered").is_dir()
        assert sandbox_path("step2-processed.txt").is_file()
        assert sandbox_path("step3-report.txt").is_file()

        # The middle step went through the remote path and left a remote task.
        remote = [t for t in dispatcher.all() if t.workflow_step_id == "process"]
        assert len(remote) == 1
        assert remote[0].target_device == "device-b"
        assert remote[0].status is RemoteTaskStatus.COMPLETED

        # Its structured output reached the execution context (step 15).
        transferred = execution.context["remote_process"]
        assert transferred["device"] == "device-b"
        assert transferred["status"] == "COMPLETED"
        assert transferred["verification"]["status"] != "FAIL"

    @pytest.mark.asyncio
    async def test_steps_on_different_devices_are_not_serialised_against_each_other(
        self, two_workers
    ):
        """Two desktops are two desktops (step 28 the other way round)."""
        from workflows.engine import parallel_batches
        from workflows.models import WorkflowStep

        steps = [
            WorkflowStep(step_id="a", action="open_application",
                         parameters={"name": "notepad"}, target_device="device-b"),
            WorkflowStep(step_id="b", action="open_application",
                         parameters={"name": "notepad"}, target_device="device-c"),
        ]
        batches = parallel_batches(steps, max_parallel=4)
        assert len(batches) == 1  # they may run together

        same_machine = [
            WorkflowStep(step_id="a", action="open_application",
                         parameters={"name": "notepad"}, target_device="device-b"),
            WorkflowStep(step_id="b", action="open_application",
                         parameters={"name": "calculator"}, target_device="device-b"),
        ]
        assert len(parallel_batches(same_machine, max_parallel=4)) == 2

    @pytest.mark.asyncio
    async def test_a_dry_run_of_a_distributed_workflow_dispatches_nothing(
        self, two_workers
    ):
        from distributed.dispatch import dispatcher
        from workflows.engine import engine
        from workflows.models import Permission, Workflow, WorkflowStep

        workflow = Workflow(
            name="Would run remotely",
            approved_permissions=[Permission.FILESYSTEM_WRITE],
            steps=[
                WorkflowStep(
                    step_id="remote",
                    action="create_folder",
                    parameters={"name": "dry-run-should-not-exist", "location": "sandbox"},
                    target_device="device-b",
                    permissions=[Permission.FILESYSTEM_WRITE],
                )
            ],
        )

        execution, _ = engine.start(workflow, dry_run=True)
        await engine.run(workflow, execution)

        assert not sandbox_path("dry-run-should-not-exist").exists()
        assert dispatcher.all() == []

    @pytest.mark.asyncio
    async def test_a_workflow_targeting_an_untrusted_device_will_not_validate(
        self, two_workers
    ):
        from distributed.registry import registry
        from workflows.models import Workflow, WorkflowStep
        from workflows.validator import validate

        await registry.revoke("device-c")

        workflow = Workflow(
            name="Bad target",
            steps=[
                WorkflowStep(step_id="s", action="create_folder",
                             parameters={"name": "x", "location": "sandbox"},
                             target_device="device-c")
            ],
        )
        report = validate(workflow)

        assert not report.valid
        assert any(i.code == "untrusted_device" for i in report.errors)

    @pytest.mark.asyncio
    async def test_a_workflow_targeting_an_unknown_device_will_not_validate(
        self, two_workers
    ):
        from workflows.models import Workflow, WorkflowStep
        from workflows.validator import validate

        workflow = Workflow(
            name="Ghost target",
            steps=[
                WorkflowStep(step_id="s", action="create_folder",
                             parameters={"name": "x", "location": "sandbox"},
                             target_device="never-paired")
            ],
        )
        report = validate(workflow)

        assert not report.valid
        assert any(i.code == "unknown_device" for i in report.errors)


# ---------------------------------------------------------------------------
# Step 40: disconnect and recovery
# ---------------------------------------------------------------------------


class TestDisconnectAndRecovery:
    @pytest.mark.asyncio
    async def test_a_device_lost_mid_flight_parks_the_task_rather_than_failing_it(
        self, fleet, monkeypatch
    ):
        """We do not know whether the work happened, so we do not claim to."""
        from distributed.dispatch import dispatcher

        auto_approve(monkeypatch)
        fleet.disconnect("device-b")

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "mid-flight", "location": "sandbox"},
        )
        result = await dispatcher.dispatch(task)

        assert result.task.status is RemoteTaskStatus.WAITING_FOR_DEVICE
        assert "outcome on the target device is unknown" in result.task.error
        assert result.error_code is DeviceError.TRANSPORT_FAILED

    @pytest.mark.asyncio
    async def test_a_parked_task_is_not_retried_on_its_own(self, fleet, monkeypatch):
        """Steps 26 and 40: never blindly replay a side-effecting action."""
        from distributed.dispatch import dispatcher

        auto_approve(monkeypatch)
        fleet.disconnect("device-b")

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "not-replayed", "location": "sandbox"},
        )
        await dispatcher.dispatch(task)
        attempts_after_failure = task.attempts

        fleet.reconnect("device-b")
        # Nothing drives it. Time passing is not a reason to act.
        await dispatcher.on_device_offline("device-b")

        assert task.attempts == attempts_after_failure
        assert not sandbox_path("not-replayed").exists()

    @pytest.mark.asyncio
    async def test_reconnecting_and_resuming_completes_the_work(self, fleet, monkeypatch):
        from distributed.dispatch import dispatcher

        auto_approve(monkeypatch)
        fleet.disconnect("device-b")

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "after-recovery", "location": "sandbox"},
        )
        await dispatcher.dispatch(task)
        assert task.status is RemoteTaskStatus.WAITING_FOR_DEVICE

        fleet.reconnect("device-b")
        result = await dispatcher.resume(task.task_id)

        assert result.dispatched, result.reason
        assert result.task.status is RemoteTaskStatus.COMPLETED
        assert result.task.attempts == 2  # the resume is counted, not hidden
        assert sandbox_path("after-recovery").is_dir()

    @pytest.mark.asyncio
    async def test_a_parked_task_can_be_cancelled_instead(self, fleet, monkeypatch):
        from distributed.dispatch import dispatcher

        auto_approve(monkeypatch)
        fleet.disconnect("device-b")

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "abandoned", "location": "sandbox"},
        )
        await dispatcher.dispatch(task)

        ok, _ = await dispatcher.cancel(task.task_id)
        assert ok
        assert task.status is RemoteTaskStatus.CANCELLED

    @pytest.mark.asyncio
    async def test_resuming_is_refused_while_the_device_is_still_away(
        self, fleet, monkeypatch
    ):
        from distributed.dispatch import dispatcher
        from distributed.registry import registry

        auto_approve(monkeypatch)
        fleet.disconnect("device-b")

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "still-away", "location": "sandbox"},
        )
        await dispatcher.dispatch(task)

        registry.get("device-b").status = DeviceStatus.OFFLINE
        result = await dispatcher.resume(task.task_id)

        assert not result.dispatched
        assert task.status is RemoteTaskStatus.WAITING_FOR_DEVICE  # still parked

    @pytest.mark.asyncio
    async def test_a_device_going_offline_parks_everything_in_flight(self, fleet):
        from distributed.dispatch import dispatcher

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "in-flight", "location": "sandbox"},
        )
        task.status = RemoteTaskStatus.RUNNING
        dispatcher._tasks[task.task_id] = task

        parked = await dispatcher.on_device_offline("device-b")

        assert parked == [task.task_id]
        assert task.status is RemoteTaskStatus.WAITING_FOR_DEVICE

    @pytest.mark.asyncio
    async def test_a_restart_parks_interrupted_tasks_and_adopts_them(self, fleet):
        """Step 40 across a process boundary."""
        from distributed.dispatch import dispatcher
        from distributed.store import tasks as task_store

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "interrupted", "location": "sandbox"},
        )
        task.status = RemoteTaskStatus.RUNNING
        task_store.save(task)

        dispatcher.clear()  # "the process died"
        restored = dispatcher.restore()

        assert restored == 1
        adopted = dispatcher.get(task.task_id)
        assert adopted.status is RemoteTaskStatus.WAITING_FOR_DEVICE
        assert "your decision" in adopted.error

    @pytest.mark.asyncio
    async def test_heartbeat_polling_notices_a_device_and_parks_its_work(
        self, fleet, monkeypatch
    ):
        from distributed.dispatch import dispatcher
        from distributed.manager import manager
        from distributed.registry import registry

        task = await dispatcher.create(
            target_device="device-b", tool="create_folder",
            parameters={"name": "orphaned", "location": "sandbox"},
        )
        task.status = RemoteTaskStatus.RUNNING
        dispatcher._tasks[task.task_id] = task

        fleet.disconnect("device-b")
        registry.heartbeat_timeout = 0.0
        registry.missed_limit = 2

        first = await manager.poll_once()
        assert first["silent"] == ["device-b"]
        assert first["went_offline"] == []       # one miss is not an outage

        second = await manager.poll_once()
        assert second["went_offline"] == ["device-b"]
        assert task.task_id in second["parked_tasks"]
        assert task.status is RemoteTaskStatus.WAITING_FOR_DEVICE

    @pytest.mark.asyncio
    async def test_a_reconnecting_device_comes_back_online_through_a_real_probe(
        self, fleet
    ):
        from distributed.manager import manager
        from distributed.registry import registry

        fleet.disconnect("device-b")
        registry.heartbeat_timeout = 0.0
        registry.missed_limit = 2
        await manager.poll_once()
        await manager.poll_once()
        assert registry.get("device-b").status is DeviceStatus.OFFLINE

        fleet.reconnect("device-b")
        answered = await manager.probe("device-b")

        assert answered
        assert registry.get("device-b").status is DeviceStatus.ONLINE
        assert registry.get("device-b").missed_heartbeats == 0
