"""Phase 12: workflow domain model, state machine, and validation.

The tests that matter most are the refusals — an unbounded loop, a cycle, a
tool that does not exist, an external side effect with no human gate. A
workflow engine's job is to be boring and safe on a Tuesday morning when
nobody is watching it run.
"""

from __future__ import annotations

import json

from intelligence.actions import RiskLevel
from workflows.models import (
    MAX_LOOP_ITERATIONS,
    MAX_STEPS,
    Artifact,
    Condition,
    ConditionCheck,
    ExecutionState,
    Permission,
    ResourceLimits,
    RetryPolicy,
    ScheduleKind,
    StepKind,
    StepResult,
    Trigger,
    TriggerType,
    Verification,
    Workflow,
    WorkflowExecution,
    WorkflowStatus,
    WorkflowStep,
    can_transition,
)
from workflows.validator import execution_order, validate


def step(step_id: str, action: str = "take_screenshot", **kwargs) -> WorkflowStep:
    base = {"description": f"do {step_id}", "parameters": {}}
    base.update(kwargs)
    return WorkflowStep(step_id=step_id, action=action, **base)


def workflow(*steps: WorkflowStep, name: str = "Test workflow", **kwargs) -> Workflow:
    return Workflow(name=name, steps=list(steps), **kwargs)


class TestDomainModel:
    def test_a_workflow_round_trips(self):
        original = workflow(
            step("a"),
            step("b", depends_on=["a"]),
            trigger=Trigger(type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.WEEKDAYS, at="09:00"),
        )
        restored = Workflow.from_dict(original.to_dict())
        assert restored.name == original.name
        assert [s.step_id for s in restored.steps] == ["a", "b"]
        assert restored.trigger.schedule_kind is ScheduleKind.WEEKDAYS
        assert restored.trigger.at == "09:00"

    def test_it_serialises_to_json(self):
        json.dumps(workflow(step("a")).to_dict())

    def test_workflow_risk_is_the_riskiest_step(self):
        flow = workflow(
            step("safe", risk=RiskLevel.LOW),
            step("risky", risk=RiskLevel.HIGH),
            step("medium", risk=RiskLevel.MEDIUM),
        )
        assert flow.risk is RiskLevel.HIGH

    def test_an_empty_workflow_is_low_risk(self):
        assert Workflow(name="empty").risk is RiskLevel.LOW

    def test_required_permissions_are_the_union_of_steps(self):
        flow = workflow(
            step("a", permissions=[Permission.FILESYSTEM_READ]),
            step("b", permissions=[Permission.FILESYSTEM_READ, Permission.DESKTOP_CONTROL]),
        )
        assert flow.required_permissions == [
            Permission.FILESYSTEM_READ,
            Permission.DESKTOP_CONTROL,
        ]

    def test_unapproved_permissions_are_reported(self):
        flow = workflow(step("a", permissions=[Permission.FILESYSTEM_WRITE]))
        assert flow.unapproved_permissions == [Permission.FILESYSTEM_WRITE]
        flow.approved_permissions = [Permission.FILESYSTEM_WRITE]
        assert flow.unapproved_permissions == []

    def test_a_new_version_does_not_mutate_the_old_one(self):
        """An execution already running holds the version it started with."""
        original = workflow(step("a"), name="Morning")
        original.status = WorkflowStatus.ENABLED
        v2 = original.next_version()

        v2.name = "Morning v2"
        v2.steps.append(step("b"))

        assert original.version == 1 and v2.version == 2
        assert original.name == "Morning"
        assert len(original.steps) == 1
        assert v2.status is WorkflowStatus.DRAFT

    def test_limits_are_clamped_to_the_ceilings(self):
        flow = Workflow.from_dict(
            {"name": "greedy", "limits": {"max_steps": 9999, "max_parallel": 500}}
        )
        assert flow.limits.max_steps == MAX_STEPS
        assert flow.limits.max_parallel <= 4

    def test_step_lookup(self):
        flow = workflow(step("a"), step("b"))
        assert flow.step("b") is not None
        assert flow.step("nope") is None


class TestExecutionStateMachine:
    def test_the_happy_path_is_allowed(self):
        chain = [
            ExecutionState.CREATED, ExecutionState.VALIDATING, ExecutionState.READY,
            ExecutionState.RUNNING, ExecutionState.COMPLETED,
        ]
        for current, target in zip(chain, chain[1:]):
            assert can_transition(current, target), f"{current} -> {target}"

    def test_a_run_cannot_skip_validation(self):
        assert not can_transition(ExecutionState.CREATED, ExecutionState.RUNNING)
        assert not can_transition(ExecutionState.CREATED, ExecutionState.COMPLETED)

    def test_terminal_states_are_final(self):
        for state in (ExecutionState.COMPLETED, ExecutionState.FAILED, ExecutionState.CANCELLED):
            assert state.terminal
            assert not can_transition(state, ExecutionState.RUNNING)

    def test_anything_running_can_be_cancelled(self):
        assert can_transition(ExecutionState.RUNNING, ExecutionState.CANCELLED)
        assert can_transition(ExecutionState.PAUSED, ExecutionState.CANCELLED)
        assert can_transition(ExecutionState.WAITING_FOR_APPROVAL, ExecutionState.CANCELLED)

    def test_transition_refuses_and_explains(self):
        execution = WorkflowExecution(workflow_id="wf")
        ok, reason = execution.transition(ExecutionState.COMPLETED)
        assert not ok
        assert "created" in reason and "completed" in reason
        assert execution.state is ExecutionState.CREATED

    def test_a_valid_transition_stamps_the_time(self):
        execution = WorkflowExecution(workflow_id="wf")
        before = execution.updated_at
        assert execution.transition(ExecutionState.VALIDATING)[0]
        assert execution.updated_at >= before

    def test_reaching_a_terminal_state_sets_finished_at(self):
        execution = WorkflowExecution(workflow_id="wf")
        for state in (ExecutionState.VALIDATING, ExecutionState.READY, ExecutionState.RUNNING,
                      ExecutionState.COMPLETED):
            execution.transition(state)
        assert execution.finished_at

    def test_transitioning_to_the_current_state_is_a_no_op(self):
        execution = WorkflowExecution(workflow_id="wf")
        assert execution.transition(ExecutionState.CREATED)[0]

    def test_waiting_states_are_flagged(self):
        assert ExecutionState.WAITING_FOR_APPROVAL.waiting
        assert ExecutionState.PAUSED.waiting
        assert not ExecutionState.RUNNING.waiting


class TestExecutionRecord:
    def test_recording_a_step_result(self):
        execution = WorkflowExecution(workflow_id="wf")
        execution.record(StepResult(step_id="a", success=True))
        assert execution.completed_ids == {"a"}
        assert execution.failed_step is None

    def test_a_failure_is_remembered(self):
        execution = WorkflowExecution(workflow_id="wf")
        execution.record(StepResult(step_id="a", success=False, error="boom"))
        assert execution.failed_step is not None
        assert execution.failed_step.error == "boom"

    def test_a_skipped_step_is_not_a_failure(self):
        execution = WorkflowExecution(workflow_id="wf")
        execution.record(StepResult(step_id="a", success=False, skipped=True))
        assert execution.failed_step is None

    def test_rerunning_a_step_replaces_its_result(self):
        """Recovery re-runs a step; history should not show it twice."""
        execution = WorkflowExecution(workflow_id="wf")
        execution.record(StepResult(step_id="a", success=False, error="boom"))
        execution.record(StepResult(step_id="a", success=True))
        assert len(execution.completed_steps) == 1
        assert execution.completed_steps[0].success

    def test_artifacts_are_capped(self):
        execution = WorkflowExecution(workflow_id="wf")
        for i in range(5):
            assert execution.add_artifact(Artifact(type="file", value=f"f{i}"), limit=5)
        assert not execution.add_artifact(Artifact(type="file", value="overflow"), limit=5)
        assert len(execution.artifacts) == 5

    def test_an_execution_round_trips(self):
        execution = WorkflowExecution(workflow_id="wf", workflow_version=3)
        execution.record(StepResult(step_id="a", success=True))
        execution.add_artifact(Artifact(type="file", value="report.txt", created_by_step="a"))
        restored = WorkflowExecution.from_dict(execution.to_dict())
        assert restored.workflow_version == 3
        assert restored.completed_ids == {"a"}
        assert restored.artifacts[0].value == "report.txt"


class TestValidation:
    def test_a_sound_workflow_validates(self):
        report = validate(workflow(step("a"), step("b", depends_on=["a"])))
        assert report.valid, report.summary()

    def test_an_unknown_tool_is_rejected(self):
        report = validate(workflow(step("a", action="run_shell")))
        assert not report.valid
        assert any(i.code == "unknown_tool" for i in report.errors)

    def test_bad_parameters_are_caught_before_enabling(self):
        report = validate(workflow(step("a", action="open_application", parameters={})))
        assert not report.valid
        assert any(i.code == "bad_parameters" for i in report.errors)

    def test_an_empty_workflow_is_rejected(self):
        assert not validate(Workflow(name="empty")).valid

    def test_a_nameless_workflow_is_rejected(self):
        assert any(i.code == "no_name" for i in validate(workflow(step("a"), name="")).errors)

    def test_an_unbounded_loop_is_rejected(self):
        """A workflow that can loop forever is a hazard, not a bug."""
        report = validate(
            workflow(
                WorkflowStep(
                    step_id="loop", kind=StepKind.LOOP, description="forever",
                    loop_over="files", max_iterations=MAX_LOOP_ITERATIONS + 1,
                )
            )
        )
        assert any(i.code == "unbounded_loop" for i in report.errors)

    def test_a_loop_with_nothing_to_iterate_is_rejected(self):
        report = validate(
            workflow(
                WorkflowStep(step_id="loop", kind=StepKind.LOOP, description="x", max_iterations=5)
            )
        )
        assert any(i.code == "loop_without_source" for i in report.errors)

    def test_a_dependency_cycle_is_detected(self):
        report = validate(
            workflow(
                step("a", depends_on=["b"]),
                step("b", depends_on=["c"]),
                step("c", depends_on=["a"]),
            )
        )
        assert any(i.code == "dependency_cycle" for i in report.errors)

    def test_self_dependency_is_detected(self):
        report = validate(workflow(step("a", depends_on=["a"])))
        assert any(i.code in {"self_dependency", "dependency_cycle"} for i in report.errors)

    def test_a_missing_dependency_is_rejected(self):
        report = validate(workflow(step("a", depends_on=["ghost"])))
        assert any(i.code == "unknown_dependency" for i in report.errors)

    def test_duplicate_step_ids_are_rejected(self):
        report = validate(workflow(step("a"), step("a")))
        assert any(i.code == "duplicate_step_id" for i in report.errors)

    def test_a_risky_step_must_declare_verification(self):
        report = validate(
            workflow(step("a", risk=RiskLevel.HIGH, verification=Verification(method="none")))
        )
        assert any(i.code == "unverified_risk" for i in report.errors)

    def test_a_risky_step_with_verification_passes(self):
        report = validate(
            workflow(
                step("a", risk=RiskLevel.HIGH,
                     verification=Verification(method="window_detection", expected_state="open"))
            )
        )
        assert report.valid, report.summary()

    def test_an_external_side_effect_needs_a_human_gate(self):
        report = validate(
            workflow(step("send", permissions=[Permission.EXTERNAL_SIDE_EFFECT]))
        )
        assert any(i.code == "unapproved_side_effect" for i in report.errors)

    def test_an_approval_step_before_it_satisfies_the_gate(self):
        report = validate(
            workflow(
                WorkflowStep(step_id="ask", kind=StepKind.APPROVAL, description="confirm",
                             approval_prompt="Send the report externally?"),
                step("send", permissions=[Permission.EXTERNAL_SIDE_EFFECT], depends_on=["ask"]),
            )
        )
        assert not any(i.code == "unapproved_side_effect" for i in report.errors)

    def test_an_approval_step_must_ask_something(self):
        report = validate(
            workflow(WorkflowStep(step_id="ask", kind=StepKind.APPROVAL, description="x"))
        )
        assert any(i.code == "no_prompt" for i in report.errors)

    def test_limits_above_the_ceiling_are_rejected(self):
        flow = workflow(step("a"))
        flow.limits = ResourceLimits(max_parallel=99)  # not clamped: set directly
        assert any(i.code == "limit_too_high" for i in validate(flow).errors)

    def test_excess_retries_are_rejected(self):
        flow = workflow(step("a", retry=RetryPolicy(max_attempts=99)))
        assert any(i.code == "too_many_retries" for i in validate(flow).errors)

    def test_a_non_positive_timeout_is_rejected(self):
        assert any(i.code == "bad_timeout" for i in validate(workflow(step("a", timeout=0))).errors)

    def test_a_condition_on_a_missing_step_is_rejected(self):
        report = validate(
            workflow(
                step("a", preconditions=[
                    Condition(check=ConditionCheck.PREVIOUS_STEP_SUCCEEDED, subject="ghost")
                ])
            )
        )
        assert any(i.code == "unknown_condition_subject" for i in report.errors)

    def test_a_missing_description_is_only_a_warning(self):
        report = validate(workflow(WorkflowStep(step_id="a", action="take_screenshot")))
        assert report.valid
        assert any(i.code == "no_description" for i in report.warnings)

    def test_too_many_steps_is_rejected(self):
        flow = workflow(*[step(f"s{i}") for i in range(MAX_STEPS + 1)])
        assert any(i.code == "too_many_steps" for i in validate(flow).errors)


class TestExecutionOrder:
    def test_independent_steps_share_a_wave(self):
        order = execution_order(workflow(step("a"), step("b"), step("c")))
        assert order == [["a", "b", "c"]]

    def test_dependencies_create_waves(self):
        order = execution_order(
            workflow(
                step("chrome"),
                step("vscode"),
                step("project", depends_on=["vscode"]),
            )
        )
        assert order[0] == ["chrome", "vscode"]
        assert order[1] == ["project"]

    def test_a_chain_is_fully_sequential(self):
        order = execution_order(
            workflow(step("a"), step("b", depends_on=["a"]), step("c", depends_on=["b"]))
        )
        assert order == [["a"], ["b"], ["c"]]

    def test_a_cycle_cannot_be_ordered(self):
        assert execution_order(
            workflow(step("a", depends_on=["b"]), step("b", depends_on=["a"]))
        ) == []

    def test_every_step_appears_exactly_once(self):
        flow = workflow(
            step("a"), step("b", depends_on=["a"]), step("c", depends_on=["a"]),
            step("d", depends_on=["b", "c"]),
        )
        flattened = [sid for wave in execution_order(flow) for sid in wave]
        assert sorted(flattened) == ["a", "b", "c", "d"]
        assert len(flattened) == len(set(flattened))

    def test_a_wave_is_not_by_itself_a_safety_claim(self):
        """Sharing a wave means 'no declared dependency', not 'safe to run at once'.

        The engine still applies desktop-interference rules; this test pins the
        documented meaning so a later change cannot quietly widen it.
        """
        order = execution_order(
            workflow(
                step("click_a", action="mouse_click", parameters={"element_name": "A"}),
                step("click_b", action="mouse_click", parameters={"element_name": "B"}),
            )
        )
        assert order == [["click_a", "click_b"]]
