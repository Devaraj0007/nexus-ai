"""Phase 15 unit tests: state machine, context, planner, capability resolution,
policy gate, verification, recovery classification, limits and persistence.

These test the kernel's own logic. The end-to-end pipeline is in
`test_phase15_e2e.py` and the enforcement boundary in `test_phase15_security.py`.
"""

from __future__ import annotations

import pytest

import app.config as config_module
from kernel.capabilities import canonical, resolve, unknown_aliases, verification_for
from kernel.models import (
    ActionResult,
    ActionStatus,
    CapabilityResolution,
    ExecutionKind,
    ExecutionStatus,
    InvalidTransition,
    KernelError,
    KernelExecutionContext,
    KernelLimits,
    KernelPlanStep,
    KernelState,
    Provider,
    VerificationState,
    may_transition,
)
from security.risk_classifier import RiskLevel


@pytest.fixture
def kernel_data(tmp_path, monkeypatch):
    """Point every store at a temporary directory.

    `settings.data_dir` reads the module global at call time, so the constant
    has to be repointed on the module rather than assigned on `settings`.
    """
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    from kernel.store import store

    store.clear()
    yield tmp_path
    store.clear()


def step(capability: str, **parameters) -> KernelPlanStep:
    return KernelPlanStep(
        id="step_1", capability=capability, parameters=parameters, description=capability
    )


# ---------------------------------------------------------------------------
# Section 3: the state machine
# ---------------------------------------------------------------------------


class TestStateMachine:
    def test_every_state_in_the_spec_exists(self):
        expected = {
            "CREATED", "INTENT_ANALYSIS", "CONTEXT_BUILDING", "PLANNING",
            "CAPABILITY_RESOLUTION", "POLICY_CHECK", "WAITING_FOR_PERMISSION",
            "READY", "EXECUTING", "OBSERVING", "VERIFYING", "RECOVERING",
            "COMPLETED", "FAILED", "CANCELLED",
        }
        assert {s.value for s in KernelState} == expected

    def test_a_legal_transition_is_recorded(self):
        context = KernelExecutionContext(request="anything")
        context.transition(KernelState.CONTEXT_BUILDING)
        assert context.state is KernelState.CONTEXT_BUILDING
        assert context.timeline[-1].stage == "context_building"

    def test_an_illegal_transition_is_rejected(self):
        context = KernelExecutionContext(request="anything")
        with pytest.raises(InvalidTransition):
            context.transition(KernelState.EXECUTING)
        assert context.state is KernelState.CREATED

    def test_execution_is_unreachable_without_the_policy_gate(self):
        """The property the whole phase turns on: nothing reaches EXECUTING
        except from READY, and READY only follows POLICY_CHECK."""
        into_executing = [s for s in KernelState if may_transition(s, KernelState.EXECUTING)]
        assert into_executing == [KernelState.READY]

        into_ready = {s for s in KernelState if may_transition(s, KernelState.READY)}
        assert into_ready == {KernelState.POLICY_CHECK, KernelState.WAITING_FOR_PERMISSION}

    def test_capability_resolution_cannot_skip_to_execution(self):
        assert not may_transition(KernelState.CAPABILITY_RESOLUTION, KernelState.EXECUTING)
        assert not may_transition(KernelState.PLANNING, KernelState.EXECUTING)
        assert not may_transition(KernelState.CREATED, KernelState.COMPLETED)

    def test_every_live_state_can_be_cancelled(self):
        for state in KernelState:
            if state.terminal:
                continue
            assert may_transition(state, KernelState.CANCELLED), state

    def test_terminal_states_go_nowhere(self):
        for state in (KernelState.COMPLETED, KernelState.FAILED, KernelState.CANCELLED):
            assert state.terminal
            assert not any(may_transition(state, other) for other in KernelState)


# ---------------------------------------------------------------------------
# Section 2: the execution context
# ---------------------------------------------------------------------------


class TestExecutionContext:
    def test_it_carries_every_field_the_spec_names(self):
        context = KernelExecutionContext(request="open chrome")
        payload = context.to_dict()
        for field in (
            "execution_id", "task_id", "user_id", "source_device", "target_device",
            "intent", "context", "workflow", "skill", "plan", "permissions",
            "policy", "risk", "state", "observations", "verification", "artifacts",
            "created_at", "updated_at", "limits",
        ):
            assert field in payload, field

    def test_a_task_id_defaults_to_the_execution_id(self):
        context = KernelExecutionContext()
        assert context.task_id == context.execution_id

    def test_limits_are_clamped_on_construction(self):
        context = KernelExecutionContext(
            limits=KernelLimits(max_runtime_seconds=99999, max_steps=9999)
        )
        assert context.limits.max_runtime_seconds == 1800.0
        assert context.limits.max_steps == 100

    def test_the_serialised_context_holds_no_parameters(self):
        """Parameters are where a path or a pasted credential would be, and the
        context is written to disk and broadcast over the socket."""
        context = KernelExecutionContext(request="write my password to a file")
        context.context = {"parameters_keys": ["path", "content"]}
        payload = context.to_dict()
        assert "parameters" not in payload
        assert payload["context"]["parameters_keys"] == ["path", "content"]


# ---------------------------------------------------------------------------
# Section 6: capability resolution
# ---------------------------------------------------------------------------


class TestCapabilityResolution:
    def test_every_alias_points_at_a_registered_tool(self):
        assert unknown_aliases() == []
        assert canonical("desktop.open_application") == "open_application"
        assert canonical("tool:take_screenshot") == "take_screenshot"

    def test_a_registered_tool_resolves_to_a_local_provider(self):
        resolution = resolve(step("take_screenshot"))
        assert resolution.available
        assert resolution.provider is Provider.LOCAL_TOOL
        assert resolution.handle == "take_screenshot"
        assert resolution.target == ""

    def test_a_desktop_tool_resolves_to_a_desktop_action(self):
        resolution = resolve(step("open_application", name="chrome"))
        assert resolution.provider is Provider.DESKTOP_ACTION
        assert resolution.verification == "window_exists"

    def test_an_unknown_capability_is_unavailable_not_empty(self):
        resolution = resolve(step("summon_a_daemon"))
        assert not resolution.available
        assert resolution.error_code is KernelError.CAPABILITY_UNAVAILABLE
        assert resolution.provider is None
        # An unknown thing is treated as maximally risky, never as harmless.
        assert resolution.risk is RiskLevel.HIGH_RISK

    def test_an_unknown_skill_is_unavailable(self):
        resolution = resolve(step("skill:not-installed"))
        assert not resolution.available
        assert resolution.error_code is KernelError.CAPABILITY_UNAVAILABLE

    def test_an_unknown_workflow_is_unavailable(self, kernel_data):
        resolution = resolve(step("workflow:no-such-flow"))
        assert not resolution.available
        assert resolution.error_code is KernelError.CAPABILITY_UNAVAILABLE

    def test_an_unknown_device_is_unavailable(self, monkeypatch):
        from app.config import settings

        monkeypatch.setattr(settings, "distributed_enabled", True)
        resolution = resolve(step("take_screenshot"), target_device="ghost-device")
        assert not resolution.available
        assert resolution.error_code is KernelError.CAPABILITY_UNAVAILABLE

    def test_remote_resolution_is_refused_when_distributed_is_off(self, monkeypatch):
        from app.config import settings

        monkeypatch.setattr(settings, "distributed_enabled", False)
        resolution = resolve(step("take_screenshot"), target_device="device-b")
        assert not resolution.available
        assert "disabled" in resolution.reason

    def test_the_verification_capability_follows_the_tool_category(self):
        assert verification_for("open_application") == "window_exists"
        assert verification_for("create_file") == "path_exists"
        assert verification_for("observe_screen") == "observation_recorded"
        assert verification_for("nonexistent") == ""

    def test_application_profiles_participate(self):
        """Pillar 3: a profile influences how a step is observed, never whether
        it is allowed."""
        resolution = resolve(step("open_application", name="chrome"))
        assert resolution.profile.get("known") is True
        assert resolution.profile.get("application")


# ---------------------------------------------------------------------------
# Section 5: the planner contract
# ---------------------------------------------------------------------------


class TestPlannerContract:
    def test_a_plan_step_carries_no_executable_text(self):
        fields = set(KernelPlanStep.__dataclass_fields__)
        assert fields == {
            "id", "capability", "parameters", "target", "description",
            "risk", "verification", "optional",
        }
        assert "command" not in fields and "code" not in fields

    def test_unregistered_capabilities_are_dropped_from_a_plan(self):
        from ai.schemas import PlanStep
        from kernel.planner import from_steps

        plan, dropped = from_steps(
            "do two things",
            [
                PlanStep(tool="take_screenshot", parameters={}),
                PlanStep(tool="rm_minus_rf", parameters={"path": "/"}),
            ],
        )
        assert [s.capability for s in plan.steps] == ["take_screenshot"]
        assert dropped == ["rm_minus_rf"]

    def test_risk_comes_from_the_registry_not_the_model(self):
        from ai.schemas import PlanStep
        from kernel.planner import from_steps

        plan, _ = from_steps(
            "delete something",
            [PlanStep(tool="delete_file", parameters={"path": "sandbox/x.txt"})],
        )
        assert plan.steps[0].risk >= RiskLevel.SENSITIVE

    def test_an_explicit_plan_is_still_a_plan(self):
        from kernel.planner import explicit_plan

        plan = explicit_plan(
            kind=ExecutionKind.SKILL, goal="research", capability="skill:browser-research"
        )
        assert len(plan.steps) == 1
        assert plan.source == "explicit"
        assert plan.steps[0].capability == "skill:browser-research"

    def test_intent_narration_never_enters_the_kernel(self):
        from ai.schemas import Intent
        from kernel.planner import intent_to_dict

        payload = intent_to_dict(
            Intent(goal="open chrome", reasoning="first I considered... then I decided...")
        )
        assert "reasoning" not in payload
        assert payload["goal"] == "open chrome"


# ---------------------------------------------------------------------------
# Section 7: the policy gate
# ---------------------------------------------------------------------------


class TestPolicyGate:
    def test_an_unresolved_capability_never_reaches_a_provider(self):
        from kernel.policy import gate

        target = step("not_a_tool")
        decision = gate(target, resolve(target), execution_id="exec-1")
        assert not decision.allowed
        assert decision.error_code is KernelError.CAPABILITY_UNAVAILABLE

    def test_a_safe_tool_is_allowed_without_a_prompt(self):
        from kernel.policy import gate

        target = step("get_system_info")
        decision = gate(target, resolve(target), execution_id="exec-1")
        assert decision.allowed
        assert not decision.requires_permission

    def test_a_protected_path_is_blocked(self):
        from kernel.policy import gate

        target = step("write_file", path="C:/Windows/System32/hosts", content="x")
        decision = gate(target, resolve(target), execution_id="exec-1")
        assert not decision.allowed
        assert decision.error_code is KernelError.POLICY_BLOCKED

    def test_paranoid_mode_raises_the_prompt_threshold(self, paranoid_mode):
        from kernel.policy import gate

        target = step("create_folder", name="notes", location="sandbox")
        decision = gate(target, resolve(target), execution_id="exec-1")
        assert decision.allowed
        assert decision.requires_permission

    def test_a_plan_is_preflighted_as_a_whole(self):
        from kernel.policy import preflight

        steps = [
            KernelPlanStep(id="step_1", capability="take_screenshot"),
            KernelPlanStep(id="step_2", capability="not_a_tool"),
        ]
        resolutions = [resolve(s) for s in steps]
        allowed, decisions, reason = preflight(steps, resolutions, execution_id="exec-1")
        assert not allowed
        assert "step 2" in reason
        assert len(decisions) == 2


# ---------------------------------------------------------------------------
# Section 9: verification
# ---------------------------------------------------------------------------


class TestVerification:
    def test_the_four_states_exist(self):
        assert {v.value for v in VerificationState} == {"PASS", "FAIL", "UNKNOWN", "TIMEOUT"}

    def test_a_pass_verdict_reads_as_pass(self):
        from kernel.verification import read

        result = ActionResult(status=ActionStatus.SUCCESS, verification={"verdict": "pass"})
        state, _ = read(result)
        assert state is VerificationState.PASS

    def test_an_uncertain_verdict_reads_as_unknown_not_pass(self):
        from kernel.verification import read

        result = ActionResult(status=ActionStatus.SUCCESS, verification={"verdict": "uncertain"})
        state, _ = read(result)
        assert state is VerificationState.UNKNOWN

    def test_an_important_action_is_not_successful_while_unverified(self):
        from kernel.verification import settle

        important = KernelPlanStep(
            id="step_1", capability="create_file", risk=RiskLevel.MODERATE
        )
        result = ActionResult(status=ActionStatus.SUCCESS, provider=Provider.LOCAL_TOOL)
        counted, why = settle(important, result, VerificationState.UNKNOWN)
        assert not counted
        assert "inconclusive" in why

    def test_a_low_risk_action_survives_an_inconclusive_check(self):
        from kernel.verification import settle

        trivial = KernelPlanStep(id="step_1", capability="take_screenshot", risk=RiskLevel.SAFE)
        result = ActionResult(status=ActionStatus.SUCCESS, provider=Provider.LOCAL_TOOL)
        counted, _ = settle(trivial, result, VerificationState.UNKNOWN)
        assert counted

    def test_one_failure_makes_the_whole_execution_unverified(self):
        from kernel.verification import aggregate

        assert aggregate([VerificationState.PASS, VerificationState.FAIL]) is VerificationState.FAIL
        assert aggregate([VerificationState.PASS, VerificationState.PASS]) is VerificationState.PASS
        assert (
            aggregate([VerificationState.PASS, VerificationState.UNKNOWN])
            is VerificationState.UNKNOWN
        )
        assert aggregate([]) is VerificationState.UNKNOWN


# ---------------------------------------------------------------------------
# Section 10: failure classification and safe retry
# ---------------------------------------------------------------------------


class TestRecoveryClassification:
    def test_a_policy_block_is_terminal(self):
        from kernel.recovery import FailureClass, classify

        result = ActionResult(status=ActionStatus.BLOCKED, policy_blocked=True)
        failure = classify(result, VerificationState.UNKNOWN)
        assert failure is FailureClass.POLICY_BLOCKED
        assert failure.terminal

    def test_a_denied_permission_is_terminal(self):
        from kernel.recovery import FailureClass, classify

        result = ActionResult(status=ActionStatus.BLOCKED, permission_denied=True)
        assert classify(result, VerificationState.UNKNOWN) is FailureClass.PERMISSION_DENIED
        assert FailureClass.PERMISSION_DENIED.terminal

    def test_a_tool_error_is_not_terminal(self):
        from kernel.recovery import FailureClass, classify

        result = ActionResult(status=ActionStatus.FAILED, error="the window did not appear")
        failure = classify(result, VerificationState.UNKNOWN)
        assert failure is FailureClass.TOOL_ERROR
        assert not failure.terminal

    def test_a_destructive_action_is_never_retried_blindly(self):
        from kernel.recovery import safe_to_retry

        target = KernelPlanStep(
            id="step_1", capability="delete_file", risk=RiskLevel.SENSITIVE
        )
        ok, why = safe_to_retry(target, resolve(target))
        assert not ok
        assert why

    def test_a_read_only_action_is_safe_to_retry(self):
        from kernel.recovery import safe_to_retry

        target = KernelPlanStep(id="step_1", capability="take_screenshot", risk=RiskLevel.SAFE)
        ok, _ = safe_to_retry(target, resolve(target))
        assert ok

    def test_a_remote_action_is_not_re_dispatched_automatically(self):
        from kernel.recovery import safe_to_retry

        target = KernelPlanStep(id="step_1", capability="create_folder", risk=RiskLevel.MODERATE)
        resolution = CapabilityResolution(
            capability="create_folder",
            provider=Provider.REMOTE_TOOL,
            handle="create_folder",
            target="device-b",
            available=True,
        )
        ok, why = safe_to_retry(target, resolution)
        assert not ok
        assert "remote" in why


# ---------------------------------------------------------------------------
# Section 13: resource limits
# ---------------------------------------------------------------------------


class TestLimits:
    def test_a_caller_cannot_raise_the_ceilings(self):
        limits = KernelLimits(
            max_runtime_seconds=10**9, max_steps=10**6, max_retries=99,
            max_tool_calls=10**6, max_parallel=999,
        ).clamped()
        assert limits.max_runtime_seconds == 1800.0
        assert limits.max_steps == 100
        assert limits.max_retries == 5
        assert limits.max_tool_calls == 200
        assert limits.max_parallel == 8

    def test_limits_round_trip_through_a_dict(self):
        limits = KernelLimits.from_dict({"max_steps": 3, "max_retries": 0})
        assert limits.max_steps == 3
        assert limits.max_retries == 0


# ---------------------------------------------------------------------------
# Section 25: persistence
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_an_active_execution_is_checkpointed_and_read_back(self, kernel_data):
        from kernel.store import store

        context = KernelExecutionContext(request="open chrome")
        assert store.save(context)
        loaded = store.load(context.execution_id)
        assert loaded is not None
        assert loaded["request"] == "open chrome"

    def test_a_tampered_record_is_refused(self, kernel_data):
        import json

        from kernel.store import store

        context = KernelExecutionContext(request="open chrome")
        store.save(context)
        path = store.active_dir / f"{context.execution_id}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["request"] = "delete everything"
        path.write_text(json.dumps(payload), encoding="utf-8")
        assert store.load(context.execution_id) is None

    def test_an_interrupted_execution_is_reported_not_resumed(self, kernel_data):
        from kernel.store import store

        context = KernelExecutionContext(request="open chrome")
        context.transition(KernelState.CONTEXT_BUILDING)
        store.save(context)

        stranded = store.sweep()
        assert len(stranded) == 1
        assert stranded[0]["execution_id"] == context.execution_id
        # Swept out of active, so a second start does not report it twice.
        assert store.load(context.execution_id) is None
        assert any(row["status"] == "INTERRUPTED" for row in store.history())


# ---------------------------------------------------------------------------
# Section 19: the unified result model
# ---------------------------------------------------------------------------


class TestResultModel:
    def test_the_six_final_states_exist(self):
        assert {s.value for s in ExecutionStatus} == {
            "SUCCESS", "PARTIAL_SUCCESS", "FAILED", "CANCELLED", "TIMEOUT", "BLOCKED",
        }

    def test_a_result_carries_every_field_the_spec_names(self):
        from kernel.models import KernelResult

        payload = KernelResult(execution_id="exec-1").to_dict()
        for field in (
            "execution_id", "status", "goal", "steps", "duration_ms", "verification",
            "artifacts", "errors", "device", "kind", "skill_id", "workflow_id",
            "tools", "telemetry",
        ):
            assert field in payload, field


# ---------------------------------------------------------------------------
# Section 20: events
# ---------------------------------------------------------------------------


class TestEvents:
    def test_every_kernel_event_the_spec_names_exists(self):
        from agent.events import Event

        names = {e.name for e in Event}
        for required in (
            "KERNEL_EXECUTION_CREATED", "KERNEL_INTENT_RESOLVED", "KERNEL_PLAN_CREATED",
            "KERNEL_CAPABILITY_RESOLVED", "KERNEL_POLICY_CHECKED",
            "KERNEL_PERMISSION_REQUIRED", "KERNEL_EXECUTION_STARTED",
            "KERNEL_ACTION_STARTED", "KERNEL_ACTION_COMPLETED",
            "KERNEL_OBSERVATION_COMPLETED", "KERNEL_VERIFICATION_COMPLETED",
            "KERNEL_RECOVERY_STARTED", "KERNEL_EXECUTION_COMPLETED",
            "KERNEL_EXECUTION_FAILED", "KERNEL_EXECUTION_CANCELLED",
        ):
            assert required in names, required

    def test_the_kernel_uses_the_existing_bus(self):
        """One bus, so a kernel action cannot act unobserved by the UI or the
        audit log."""
        import kernel.core as kernel_module
        from agent.events import bus

        assert kernel_module.bus is bus


# ---------------------------------------------------------------------------
# Section 21: observability
# ---------------------------------------------------------------------------


class TestObservability:
    def test_the_metrics_snapshot_reports_every_rate(self):
        from kernel.telemetry import metrics

        snapshot = metrics.snapshot()
        for rate in (
            "success", "failure", "verification", "recovery", "cancellation", "timeout",
        ):
            assert rate in snapshot["rates"], rate

    def test_a_stage_that_did_not_run_is_absent_not_zero(self):
        from kernel.telemetry import KernelMetrics
        from kernel.models import KernelResult

        local = KernelMetrics()
        context = KernelExecutionContext(request="x")
        context.timings.execution_ms = 12
        local.record(context, KernelResult(execution_id=context.execution_id))
        latency = local.snapshot()["latency"]
        assert "execution" in latency
        assert "recovery" not in latency
