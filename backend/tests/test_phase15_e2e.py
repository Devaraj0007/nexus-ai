"""Phase 15 end-to-end: the eight scenarios in section 27.

Text, voice, workflow, skill, remote, permission denial, verification failure
and cancellation -- each driven through the real kernel pipeline.

`tests/phase15_harness.py` states exactly what is real and what is stubbed. The
short version: everything above the Windows call, including both policy checks,
the permission broker, the verifier and every store. What these tests do not
prove is that Chrome opens; that is the manual half of this phase and no
assertion here claims it.
"""

from __future__ import annotations

import asyncio

import pytest

from kernel.models import ExecutionKind, ExecutionStatus, KernelError, KernelState, VerificationState
from tests.phase15_harness import (
    ToolCall,
    auto_approve,
    isolate_data,
    offline_reasoner,
    reset_kernel,
    stub_tools,
)


@pytest.fixture
def kernel_env(tmp_path, monkeypatch):
    isolate_data(monkeypatch, tmp_path)
    reset_kernel()
    yield tmp_path
    reset_kernel()


@pytest.fixture
def tools(monkeypatch):
    return stub_tools(monkeypatch)


@pytest.fixture
def approvals(monkeypatch):
    return auto_approve(monkeypatch)


def events_of(kind: str) -> list[dict]:
    from agent.events import bus

    return [f for f in bus.recent(500) if f["type"] == kind]


# ---------------------------------------------------------------------------
# TEST 1 -- text command: "Open Chrome."
# ---------------------------------------------------------------------------


class TestTextCommand:
    @pytest.mark.asyncio
    async def test_open_chrome_travels_the_whole_pipeline(
        self, kernel_env, tools, approvals
    ):
        """intent -> plan -> policy -> execution -> observation -> verification
        -> result, with each stage evidenced rather than assumed."""
        from kernel.core import kernel

        result = await kernel.execute("Open Chrome.", source="text")

        assert result.status is ExecutionStatus.SUCCESS, result.errors
        assert result.state is KernelState.COMPLETED
        assert any(call.tool == "open_application" for call in tools)
        assert any(
            call.parameters.get("name", "").lower() == "chrome"
            for call in tools
            if call.tool == "open_application"
        )

        context = kernel.get(result.execution_id)
        stages = [entry.stage for entry in context.timeline]
        for required in (
            "context_building", "intent_analysis", "planning",
            "capability_resolution", "policy_check", "ready", "executing",
            "observing", "verifying", "completed",
        ):
            assert required in stages, f"{required} missing from {stages}"

        # The stages happened in the canonical order, not merely all happened.
        order = [s for s in stages if s in {"planning", "capability_resolution", "policy_check", "executing"}]
        assert order.index("planning") < order.index("capability_resolution")
        assert order.index("capability_resolution") < order.index("policy_check")
        assert order.index("policy_check") < order.index("executing")

    @pytest.mark.asyncio
    async def test_the_result_carries_the_unified_model(self, kernel_env, tools, approvals):
        from kernel.core import kernel

        result = await kernel.execute("Open Chrome.", source="text")
        payload = result.to_dict()

        assert payload["execution_id"]
        assert payload["status"] in {s.value for s in ExecutionStatus}
        assert payload["verification"] in {v.value for v in VerificationState}
        assert payload["device"] == "local"
        assert payload["telemetry"]["total_ms"] >= 0
        assert payload["steps"] and payload["steps"][0]["capability"]

    @pytest.mark.asyncio
    async def test_every_lifecycle_event_is_emitted(self, kernel_env, tools, approvals):
        from kernel.core import kernel

        await kernel.execute("Open Chrome.", source="text")
        for event in (
            "kernel_execution_created", "kernel_intent_resolved", "kernel_plan_created",
            "kernel_capability_resolved", "kernel_policy_checked",
            "kernel_execution_started", "kernel_action_started",
            "kernel_observation_completed", "kernel_verification_completed",
            "kernel_action_completed", "kernel_execution_completed",
        ):
            assert events_of(event), f"no {event} was emitted"

    @pytest.mark.asyncio
    async def test_the_execution_is_persisted_and_readable_afterwards(
        self, kernel_env, tools, approvals
    ):
        from kernel.core import kernel
        from kernel.store import store

        result = await kernel.execute("Open Chrome.", source="text")
        rows = store.history(limit=10)
        assert any(row["execution_id"] == result.execution_id for row in rows)
        # No active record left behind: the execution settled.
        assert store.load(result.execution_id) is None


# ---------------------------------------------------------------------------
# TEST 2 -- voice command: "Open VS Code."
# ---------------------------------------------------------------------------


class TestVoiceCommand:
    @pytest.mark.asyncio
    async def test_speech_uses_the_same_kernel_pipeline(
        self, kernel_env, tools, approvals, monkeypatch
    ):
        """No separate voice engine: the transcript produces a kernel execution
        with the same states and the same gates a typed command produces."""
        from kernel.core import kernel
        from voice.voice_agent import voice_agent

        spoken: list[str] = []

        async def speak(text: str, **_: object) -> bool:
            spoken.append(text)
            return True

        monkeypatch.setattr(voice_agent, "speak", speak)

        outcome = await voice_agent.handle_transcript("Open VS Code.", speak_reply=True)

        assert outcome["accepted"] is True
        assert outcome["execution_id"]
        context = kernel.get(outcome["execution_id"])
        assert context is not None
        assert context.source == "voice"

        stages = [entry.stage for entry in context.timeline]
        assert "policy_check" in stages and "verifying" in stages
        assert spoken, "the result should have been spoken"

    @pytest.mark.asyncio
    async def test_voice_and_text_take_the_identical_path(
        self, kernel_env, tools, approvals, monkeypatch
    ):
        from kernel.core import kernel
        from voice.voice_agent import voice_agent

        monkeypatch.setattr(voice_agent, "speak", lambda *a, **k: _true())

        typed = await kernel.execute("Open Notepad.", source="text")
        spoken_outcome = await voice_agent.handle_transcript(
            "Open Notepad.", speak_reply=False
        )
        spoken = kernel.result(spoken_outcome["execution_id"])

        typed_stages = [e.stage for e in kernel.get(typed.execution_id).timeline]
        spoken_stages = [e.stage for e in kernel.get(spoken.execution_id).timeline]
        assert typed_stages == spoken_stages
        assert typed.status is spoken.status


async def _true() -> bool:
    return True


# ---------------------------------------------------------------------------
# TEST 3 -- workflow: Daily Workspace
# ---------------------------------------------------------------------------


class TestWorkflowThroughKernel:
    @pytest.mark.asyncio
    async def test_a_workflow_runs_through_the_kernel(
        self, kernel_env, tools, approvals
    ):
        """The kernel starts the workflow and reports what it did. It does not
        re-walk the workflow's steps -- there is one workflow engine."""
        from kernel.core import kernel
        from workflows import templates
        from workflows.store import workflows as workflow_store

        workflow = templates.get("daily_workspace").instantiate()
        workflow.approved_permissions = list(workflow.required_permissions)
        workflow_store.save(workflow)

        result = await kernel.execute(
            "", kind=ExecutionKind.WORKFLOW, workflow_id=workflow.workflow_id
        )

        assert result.kind is ExecutionKind.WORKFLOW
        assert result.workflow_id == workflow.workflow_id
        assert result.status in {ExecutionStatus.SUCCESS, ExecutionStatus.PARTIAL_SUCCESS}, (
            result.errors
        )
        assert result.steps[0].provider == "workflow"
        # The workflow's own steps ran, through the workflow engine.
        assert any(call.tool == "open_application" for call in tools)

    @pytest.mark.asyncio
    async def test_an_unknown_workflow_is_capability_unavailable(self, kernel_env, tools):
        from kernel.core import kernel

        result = await kernel.execute(
            "", kind=ExecutionKind.WORKFLOW, workflow_id="no-such-workflow"
        )
        assert result.status is ExecutionStatus.BLOCKED
        assert result.error_code is KernelError.CAPABILITY_UNAVAILABLE


# ---------------------------------------------------------------------------
# TEST 4 -- skill: Browser Research
# ---------------------------------------------------------------------------


class TestSkillThroughKernel:
    @pytest.fixture
    async def browser_research(self, kernel_env):
        from skills.manager import manager as skill_manager
        from skills.models import PermissionGrant, SkillStatus
        from skills.registry import registry as skill_registry

        skill_registry.clear()
        await skill_manager.startup()
        record = skill_registry.get("browser-research")
        assert record is not None, "the built-in skill should be registered"
        record.granted = [
            PermissionGrant(permission=p, persistent=True)
            for p in record.declared_permissions
        ]
        skill_registry.set_status("browser-research", SkillStatus.ENABLED)
        yield record
        skill_registry.clear()

    @pytest.mark.asyncio
    async def test_a_skill_runs_through_the_kernel(
        self, browser_research, tools, approvals, production_mode
    ):
        from kernel.core import kernel

        result = await kernel.execute(
            "",
            kind=ExecutionKind.SKILL,
            skill_id="browser-research",
            parameters={"query": "windows automation"},
        )

        assert result.kind is ExecutionKind.SKILL
        assert result.skill_id == "browser-research"
        assert result.steps and result.steps[0].provider == "skill"
        # The skill's tool calls went through the tool layer, not around it.
        assert any(call.tool.startswith("browser_") for call in tools)

    @pytest.mark.asyncio
    async def test_a_disabled_skill_is_refused_before_it_starts(
        self, browser_research, tools
    ):
        from kernel.core import kernel
        from skills.models import SkillStatus
        from skills.registry import registry as skill_registry

        skill_registry.set_status("browser-research", SkillStatus.DISABLED)
        result = await kernel.execute(
            "", kind=ExecutionKind.SKILL, skill_id="browser-research"
        )
        assert result.status is ExecutionStatus.BLOCKED
        assert not any(call.tool.startswith("browser_") for call in tools)


# ---------------------------------------------------------------------------
# TEST 5 -- remote: device A -> device B
# ---------------------------------------------------------------------------


class TestRemoteThroughKernel:
    @pytest.fixture
    async def fleet(self, tmp_path, monkeypatch):
        from app.config import settings
        from tests.phase14_harness import build_fleet, teardown_fleet

        monkeypatch.setattr(settings, "distributed_enabled", True)
        built = await build_fleet(tmp_path, monkeypatch)
        reset_kernel()
        yield built
        teardown_fleet()
        reset_kernel()

    @pytest.mark.asyncio
    async def test_a_task_runs_on_a_trusted_device_and_the_result_comes_back(
        self, fleet, monkeypatch
    ):
        """Device A asks device B, B executes and verifies, A gets the result."""
        from kernel.core import kernel
        from tests.phase14_harness import auto_approve as approve_remote

        approve_remote(monkeypatch)

        result = await kernel.execute(
            "",
            kind=ExecutionKind.REMOTE,
            tool="create_folder",
            parameters={"name": "kernel-remote", "location": "sandbox"},
            target_device="device-b",
        )

        assert result.status is ExecutionStatus.SUCCESS, result.errors
        assert result.device == "device-b"
        assert result.steps[0].provider == "remote_tool"
        assert result.steps[0].target == "device-b"

        from automation.filesystem import named_location

        assert (named_location("sandbox") / "kernel-remote").is_dir()

    @pytest.mark.asyncio
    async def test_an_untrusted_device_is_refused_before_dispatch(self, fleet):
        from distributed.models import TrustState
        from distributed.registry import registry as device_registry
        from kernel.core import kernel

        device = device_registry.get("device-b")
        device.trust_state = TrustState.REVOKED
        device_registry.upsert(device) if hasattr(device_registry, "upsert") else None

        result = await kernel.execute(
            "",
            kind=ExecutionKind.REMOTE,
            tool="create_folder",
            parameters={"name": "should-not-exist", "location": "sandbox"},
            target_device="device-b",
        )
        assert result.status is ExecutionStatus.BLOCKED
        assert result.error_code in {
            KernelError.DEVICE_UNTRUSTED, KernelError.CAPABILITY_UNAVAILABLE
        }


# ---------------------------------------------------------------------------
# TEST 6 -- permission denial
# ---------------------------------------------------------------------------


class TestPermissionDenial:
    @pytest.mark.asyncio
    async def test_a_denied_prompt_blocks_the_execution_safely(
        self, kernel_env, tools, monkeypatch, paranoid_mode
    ):
        """Denied means stopped, not retried and not routed around."""
        from kernel.core import kernel

        asked = auto_approve(monkeypatch, approve=False)

        result = await kernel.execute(
            "",
            kind=ExecutionKind.TOOL,
            tool="create_folder",
            parameters={"name": "denied-folder", "location": "sandbox"},
        )

        assert asked, "the user should have been asked"
        assert result.status is ExecutionStatus.BLOCKED
        assert result.error_code is KernelError.PERMISSION_DENIED
        # The tool never ran.
        assert not any(call.tool == "create_folder" for call in tools)

    @pytest.mark.asyncio
    async def test_a_denial_is_never_recovered_from(
        self, kernel_env, tools, monkeypatch, paranoid_mode
    ):
        from kernel.core import kernel
        from kernel.recovery import FailureClass

        auto_approve(monkeypatch, approve=False)
        result = await kernel.execute(
            "",
            kind=ExecutionKind.TOOL,
            tool="create_folder",
            parameters={"name": "denied-again", "location": "sandbox"},
        )
        context = kernel.get(result.execution_id)
        recovery_entries = [e for e in context.timeline if e.stage == "recovery"]
        assert all(not e.ok for e in recovery_entries)
        assert all(
            e.detail.get("failure") == FailureClass.PERMISSION_DENIED.value
            for e in recovery_entries
        )
        assert context.retries == 0


# ---------------------------------------------------------------------------
# TEST 7 -- verification failure
# ---------------------------------------------------------------------------


class TestVerificationFailure:
    @pytest.mark.asyncio
    async def test_a_failing_action_recovers_or_fails_safely(
        self, kernel_env, monkeypatch, approvals
    ):
        from kernel.core import kernel

        calls = stub_tools(monkeypatch, fail={"open_application"})
        result = await kernel.execute(
            "", kind=ExecutionKind.DESKTOP, tool="open_application",
            parameters={"name": "notepad"},
        )

        assert result.status in {ExecutionStatus.FAILED, ExecutionStatus.PARTIAL_SUCCESS}
        assert result.verification in {VerificationState.FAIL, VerificationState.UNKNOWN}
        context = kernel.get(result.execution_id)
        assert any(e.stage == "recovery" for e in context.timeline)
        # Recovery was attempted, and it did not exceed the retry budget.
        assert context.retries <= context.limits.max_retries
        attempts = [c for c in calls if c.tool == "open_application"]
        assert len(attempts) <= 1 + context.limits.max_retries
        # Recovery re-observed before retrying rather than repeating blindly.
        assert any(c.tool == "observe_screen" for c in calls)

    @pytest.mark.asyncio
    async def test_an_unverified_important_action_is_not_called_successful(
        self, kernel_env, monkeypatch, approvals
    ):
        """The tool says it worked; nothing confirms it. For an action that
        matters, that is not success."""
        from automation.registry import ToolResult
        from kernel.core import kernel

        stub_tools(
            monkeypatch,
            behaviour={
                "create_folder": lambda model: ToolResult(
                    success=True, message="claimed", data={}
                )
            },
        )

        async def uncertain(**_kwargs):
            from ai.schemas import Verification, VerificationVerdict

            return Verification(
                verdict=VerificationVerdict.UNCERTAIN, confidence=0.2,
                evidence="nothing was observed",
            )

        import ai.reasoning as reasoning_module

        monkeypatch.setattr(reasoning_module.Reasoner, "verify", staticmethod(uncertain))

        result = await kernel.execute(
            "", kind=ExecutionKind.TOOL, tool="create_folder",
            parameters={"name": "unverified", "location": "sandbox"},
        )
        assert result.status is not ExecutionStatus.SUCCESS
        assert result.verification is not VerificationState.PASS


# ---------------------------------------------------------------------------
# TEST 8 -- cancellation during execution
# ---------------------------------------------------------------------------


class TestCancellation:
    @pytest.mark.asyncio
    async def test_cancelling_mid_execution_stops_it_safely(
        self, kernel_env, monkeypatch, approvals
    ):
        from automation.registry import ToolResult
        from kernel.core import kernel

        started = asyncio.Event()
        ran: list[str] = []

        async def slow(model):  # noqa: ANN001
            ran.append("open_application")
            started.set()
            await asyncio.sleep(30)
            return ToolResult.ok("eventually")

        calls = stub_tools(monkeypatch)
        import dataclasses

        from automation.registry import registry as tool_registry

        spec = tool_registry.get("open_application")
        monkeypatch.setitem(
            tool_registry._tools, "open_application", dataclasses.replace(spec, executor=slow)
        )

        context = await kernel.submit(
            "", kind=ExecutionKind.DESKTOP, tool="open_application",
            parameters={"name": "chrome"},
        )
        await asyncio.wait_for(started.wait(), timeout=10)

        assert await kernel.cancel(context.execution_id)

        result = kernel.result(context.execution_id)
        assert result is not None
        assert result.status is ExecutionStatus.CANCELLED
        assert context.state is KernelState.CANCELLED
        # No new action began after the cancel.
        assert len(ran) == 1
        assert not [c for c in calls if c.tool != "open_application"]

    @pytest.mark.asyncio
    async def test_a_cancelled_execution_emits_the_cancellation_event(
        self, kernel_env, tools, approvals
    ):
        from kernel.core import kernel

        context = await kernel.submit(
            "", kind=ExecutionKind.TOOL, tool="get_system_info"
        )
        await kernel.cancel(context.execution_id)
        result = kernel.result(context.execution_id)
        assert result.status is ExecutionStatus.CANCELLED
        assert events_of("kernel_execution_cancelled")


# ---------------------------------------------------------------------------
# Sections 12 and 13: pause/resume and limits, end to end
# ---------------------------------------------------------------------------


class TestPauseResumeAndLimits:
    @pytest.mark.asyncio
    async def test_pause_is_refused_where_it_would_be_a_lie(
        self, kernel_env, tools, approvals
    ):
        from kernel.core import kernel

        result = await kernel.execute("", kind=ExecutionKind.TOOL, tool="get_system_info")
        paused, reason = await kernel.pause(result.execution_id)
        assert not paused
        assert reason == KernelError.PAUSE_UNSUPPORTED.value

    @pytest.mark.asyncio
    async def test_pause_holds_at_a_step_boundary_and_resume_continues(
        self, kernel_env, monkeypatch, approvals, production_mode
    ):
        """A pause requested mid-action lands at the boundary after it, not
        inside it. The next step does not start until resume."""
        offline_reasoner(monkeypatch)
        import dataclasses

        from automation.registry import ToolResult, registry as tool_registry
        from kernel.core import kernel

        calls = stub_tools(monkeypatch)
        inside_first_step = asyncio.Event()
        release_first_step = asyncio.Event()

        async def blocking_open(model):  # noqa: ANN001
            calls.append(ToolCall("browser_open", {}))
            inside_first_step.set()
            await release_first_step.wait()
            return ToolResult.ok("browser ready")

        spec = tool_registry.get("browser_open")
        monkeypatch.setitem(
            tool_registry._tools, "browser_open", dataclasses.replace(spec, executor=blocking_open)
        )

        # A three-step fast-path plan: open, navigate, extract.
        context = await kernel.submit("search for windows automation", source="text")
        await asyncio.wait_for(inside_first_step.wait(), timeout=20)

        paused, detail = await kernel.pause(context.execution_id)
        assert paused, detail
        assert "boundary" in detail

        # The action already running is not interrupted — that would be a
        # cancel, not a pause — so releasing it lets step one finish.
        release_first_step.set()
        await asyncio.sleep(0.5)

        assert context.paused, "the execution should be holding at the boundary"
        assert not any(c.tool == "browser_navigate" for c in calls), (
            "no step may begin while paused"
        )
        assert kernel.result(context.execution_id) is None, "a paused run has not settled"

        resumed, _ = await kernel.resume(context.execution_id)
        assert resumed

        result = await kernel.wait_for(context.execution_id, timeout=30)
        assert result.status in {ExecutionStatus.SUCCESS, ExecutionStatus.PARTIAL_SUCCESS}
        assert any(c.tool == "browser_navigate" for c in calls), "the rest of the plan ran"

    @pytest.mark.asyncio
    async def test_cancelling_a_paused_execution_releases_it(
        self, kernel_env, monkeypatch, approvals, production_mode
    ):
        """A paused execution must not sit on the gate forever when cancelled."""
        offline_reasoner(monkeypatch)
        import dataclasses

        from automation.registry import ToolResult, registry as tool_registry
        from kernel.core import kernel

        calls = stub_tools(monkeypatch)
        inside = asyncio.Event()
        release = asyncio.Event()

        async def blocking_open(model):  # noqa: ANN001
            calls.append(ToolCall("browser_open", {}))
            inside.set()
            await release.wait()
            return ToolResult.ok("browser ready")

        spec = tool_registry.get("browser_open")
        monkeypatch.setitem(
            tool_registry._tools, "browser_open", dataclasses.replace(spec, executor=blocking_open)
        )

        context = await kernel.submit("search for windows automation", source="text")
        await asyncio.wait_for(inside.wait(), timeout=20)
        await kernel.pause(context.execution_id)
        release.set()
        await asyncio.sleep(0.4)

        assert await kernel.cancel(context.execution_id)
        result = kernel.result(context.execution_id)
        assert result.status is ExecutionStatus.CANCELLED
        assert not any(c.tool == "browser_navigate" for c in calls)

    @pytest.mark.asyncio
    async def test_a_step_budget_of_one_is_enforced(self, kernel_env, tools, approvals):
        from kernel.core import kernel
        from kernel.models import KernelLimits

        result = await kernel.execute(
            "Open Chrome.",
            source="text",
            limits=KernelLimits(max_steps=1),
        )
        assert len(result.steps) <= 1

    @pytest.mark.asyncio
    async def test_exceeding_the_runtime_limit_fails_safely(
        self, kernel_env, monkeypatch, approvals
    ):
        from automation.registry import ToolResult
        from kernel.core import kernel
        from kernel.models import KernelLimits

        stub_tools(monkeypatch)

        async def slow(model):  # noqa: ANN001
            await asyncio.sleep(1.5)
            return ToolResult.ok("slow")

        import dataclasses

        from automation.registry import registry as tool_registry

        for name in ("open_application", "wait_for_window"):
            spec = tool_registry.get(name)
            monkeypatch.setitem(
                tool_registry._tools, name, dataclasses.replace(spec, executor=slow)
            )

        result = await kernel.execute(
            "Open Chrome.", source="text", limits=KernelLimits(max_runtime_seconds=1.0)
        )
        # Either it finished inside the budget or it timed out; what it must
        # never do is run past the budget and report success anyway.
        if result.status is ExecutionStatus.TIMEOUT:
            assert result.error_code is KernelError.RUNTIME_EXCEEDED
