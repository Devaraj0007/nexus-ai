"""Phase 11 steps 7, 13, 14, 16, 17: actions, state diff, waiting, routing."""

from __future__ import annotations

import asyncio

import pytest

from intelligence.actions import (
    ActionType,
    ComputerAction,
    RiskLevel,
    VerificationMethod,
    from_plan_step,
)
from intelligence.routing import (
    DEVICE_ONLY,
    DataClass,
    Destination,
    InferenceRouter,
    UsageTracker,
    may_leave_device,
    track,
)
from intelligence.statediff import (
    ChangeVerdict,
    compare,
    visual_difference,
)
from intelligence.waiting import WaitOutcome, wait_until


class TestActionModel:
    def test_all_fourteen_action_types_exist(self):
        assert len(ActionType) == 14

    def test_a_click_without_a_target_is_invalid(self):
        """CLICK with no target is not an action, it is a coordinate guess."""
        action = ComputerAction(action_type=ActionType.CLICK, tool="mouse_click")
        ok, reason = action.validate()
        assert not ok
        assert "target" in reason

    def test_a_click_with_a_target_is_valid(self):
        action = ComputerAction(
            action_type=ActionType.CLICK, tool="mouse_click", target="Search",
            verification_method=VerificationMethod.VISUAL_DIFF,
        )
        assert action.validate()[0]

    def test_high_risk_actions_must_declare_verification(self):
        action = ComputerAction(
            action_type=ActionType.CLOSE, tool="delete_file", target="x",
            risk_level=RiskLevel.HIGH, verification_method=VerificationMethod.NONE,
        )
        ok, reason = action.validate()
        assert not ok
        assert "verification" in reason

    def test_low_risk_actions_need_no_verification(self):
        action = ComputerAction(action_type=ActionType.MOVE, tool="mouse_move")
        assert action.validate()[0]

    def test_risk_maps_onto_the_existing_numeric_levels(self):
        assert RiskLevel.from_level(0) is RiskLevel.LOW
        assert RiskLevel.from_level(3) is RiskLevel.CRITICAL
        assert RiskLevel.CRITICAL.numeric == 3

    def test_slow_actions_get_a_longer_default_timeout(self):
        assert ComputerAction(ActionType.OPEN, "open_application").timeout > 5.0
        assert ComputerAction(ActionType.PRESS, "press_key").timeout == 5.0

    def test_an_explicit_timeout_is_respected(self):
        assert ComputerAction(ActionType.OPEN, "open_application", timeout=2.0).timeout == 2.0

    def test_it_converts_back_to_a_plan_step(self):
        """The only route to the machine stays the existing executor."""
        action = ComputerAction(
            ActionType.OPEN, "open_application", target="chrome",
            arguments={"name": "chrome"}, postconditions=["chrome is running"],
        )
        step = action.to_plan_step()
        assert step["tool"] == "open_application"
        assert step["parameters"] == {"name": "chrome"}
        assert step["expectation"] == "chrome is running"

    def test_lifting_a_plan_step_finds_the_target(self):
        action = from_plan_step({"tool": "open_application", "parameters": {"name": "notepad"}})
        assert action.action_type is ActionType.OPEN
        assert action.target == "notepad"
        assert action.verification_method is VerificationMethod.PROCESS_STATE

    def test_an_unknown_tool_claims_no_verification(self):
        """Claiming a check that will not happen is worse than admitting none."""
        action = from_plan_step({"tool": "some_new_tool", "parameters": {}})
        assert action.verification_method is VerificationMethod.NONE

    def test_lifting_reads_the_real_risk_from_the_registry(self):
        action = from_plan_step({"tool": "delete_file", "parameters": {"path": "x"}})
        assert action.risk_level.numeric >= RiskLevel.MEDIUM.numeric

    def test_click_variants_come_from_parameters_not_invented_tools(self):
        """There is one click tool; the button and count live in its arguments."""
        right = from_plan_step({"tool": "mouse_click", "parameters": {"button": "right"}})
        double = from_plan_step({"tool": "mouse_click", "parameters": {"clicks": 2}})
        plain = from_plan_step({"tool": "mouse_click", "parameters": {}})
        assert right.action_type is ActionType.RIGHT_CLICK
        assert double.action_type is ActionType.DOUBLE_CLICK
        assert plain.action_type is ActionType.CLICK

    def test_every_mapped_tool_actually_exists(self):
        from automation.registry import registry

        from intelligence.actions import _TOOL_ACTIONS

        unknown = [t for t in _TOOL_ACTIONS if not registry.has(t)]
        assert unknown == [], f"action map references missing tools: {unknown}"


class TestSmartWaiting:
    async def test_it_returns_as_soon_as_the_condition_holds(self):
        calls = 0

        async def condition():
            nonlocal calls
            calls += 1
            return calls >= 2

        result = await wait_until(condition, timeout=5, interval=0.01)
        assert result.ok
        assert result.polls == 2
        assert result.waited_ms < 3000

    async def test_it_times_out_rather_than_waiting_forever(self):
        async def never():
            return False

        result = await wait_until(never, timeout=0.2, interval=0.05)
        assert result.outcome is WaitOutcome.TIMEOUT
        assert not result.ok

    async def test_a_transient_error_does_not_end_the_wait(self):
        """An app mid-launch routinely makes one UIA query fail."""
        calls = 0

        async def flaky():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("not ready yet")
            return True

        result = await wait_until(flaky, timeout=5, interval=0.01)
        assert result.ok
        assert result.errors  # recorded, not hidden

    async def test_a_permanently_broken_check_is_distinguished_from_a_timeout(self):
        async def broken():
            raise RuntimeError("selector is invalid")

        result = await wait_until(broken, timeout=0.2, interval=0.05)
        assert result.outcome is WaitOutcome.ERROR
        assert "could never be checked" in result.detail

    async def test_the_timeout_is_capped(self, monkeypatch):
        """An absurd timeout is clamped, so there is no unbounded wait path.

        The cap is patched down for the test: asserting the real 120s ceiling
        by actually waiting it out made this test take two minutes and told us
        nothing the clamp itself does not.
        """
        import intelligence.waiting as waiting

        monkeypatch.setattr(waiting, "MAX_TIMEOUT", 0.3)

        async def never():
            return False

        result = await wait_until(never, timeout=99999, interval=0.05)
        assert result.outcome is WaitOutcome.TIMEOUT
        assert result.waited_ms < 2000

    async def test_cancellation_propagates(self):
        async def slow():
            await asyncio.sleep(10)
            return True

        task = asyncio.create_task(wait_until(slow, timeout=30))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


class TestStateDiff:
    def snapshot(self, app="notepad.exe", title="Untitled", count=3, signature=None):
        return {
            "structural": {
                "active_application": app,
                "active_window_title": title,
                "window_count": count,
                "window_titles": [f"w{i}" for i in range(count)],
            },
            "visual": {"signature": signature},
        }

    def test_nothing_moving_is_reported_as_unchanged(self):
        """The classic silent failure: the click landed on nothing."""
        before = self.snapshot(signature=[10] * 256)
        after = self.snapshot(signature=[10] * 256)
        diff = compare(before, after)
        assert diff.verdict is ChangeVerdict.UNCHANGED
        assert not diff.changed

    def test_a_new_window_is_a_change(self):
        before = self.snapshot(count=2, signature=[10] * 256)
        after = self.snapshot(count=3, signature=[10] * 256)
        diff = compare(before, after)
        assert diff.changed
        assert "windows_opened" in diff.changed_fields

    def test_a_matching_expectation_makes_it_expected(self):
        before = self.snapshot(title="Untitled", signature=[10] * 256)
        after = self.snapshot(title="Calculator", signature=[10] * 256)
        diff = compare(before, after, expectation="the Calculator window appears")
        assert diff.verdict is ChangeVerdict.EXPECTED_CHANGE

    def test_change_without_an_expectation_is_not_claimed_as_expected(self):
        before = self.snapshot(title="A", signature=[10] * 256)
        after = self.snapshot(title="B", signature=[10] * 256)
        assert compare(before, after).verdict is ChangeVerdict.UNEXPECTED_CHANGE

    def test_no_comparison_available_is_unknown_not_unchanged(self):
        diff = compare({"structural": {}, "visual": {}}, {"structural": {}, "visual": {}})
        assert diff.verdict is ChangeVerdict.UNKNOWN

    def test_visual_difference_detects_a_repaint(self):
        assert visual_difference({"signature": [0] * 256}, {"signature": [255] * 256}) == 1.0

    def test_visual_difference_ignores_noise(self):
        before = {"signature": [100] * 256}
        after = {"signature": [105] * 256}  # below the 12-level threshold
        assert visual_difference(before, after) == 0.0

    def test_missing_signatures_are_unknowable_not_zero(self):
        assert visual_difference({"signature": None}, {"signature": [1]}) == -1.0


class TestLocalFirstPolicy:
    @pytest.mark.parametrize("data_class", sorted(DEVICE_ONLY, key=lambda d: d.value))
    def test_sensitive_classes_never_leave_the_device(self, data_class):
        allowed, reason = may_leave_device(data_class)
        assert not allowed
        assert reason

    def test_screen_pixels_are_device_only(self):
        """A screenshot of this desktop may contain anything that was on it."""
        assert DataClass.SCREEN in DEVICE_ONLY

    def test_the_user_request_may_be_sent(self):
        assert may_leave_device(DataClass.USER_REQUEST)[0]

    def test_screen_work_is_refused_rather_than_sent_remotely(self):
        router = InferenceRouter()
        router.set_local_available(False)
        decision = router.route(DataClass.SCREEN)
        assert decision.destination is Destination.NONE
        assert not decision.available

    def test_local_is_preferred_when_present(self):
        router = InferenceRouter()
        router.set_local_available(True)
        assert router.route(DataClass.SCREEN).destination is Destination.LOCAL

    def test_no_local_model_ships_in_phase_11(self):
        from intelligence.routing import router as live_router

        assert live_router.local_available is False

    def test_a_rejected_destination_says_why(self):
        router = InferenceRouter()
        decision = router.route(DataClass.SCREEN)
        assert decision.rejected
        assert all(reason for _, reason in decision.rejected)


class TestUsageTracking:
    def test_calls_and_latency_are_recorded(self):
        tracker = UsageTracker()
        tracker.record("nvidia", latency_ms=100, model="m")
        tracker.record("nvidia", latency_ms=300, model="m")
        usage = tracker.get("nvidia")
        assert usage.calls == 2
        assert usage.average_latency_ms == 200

    def test_failures_are_counted_separately(self):
        tracker = UsageTracker()
        tracker.record("nvidia", latency_ms=10)
        tracker.record("nvidia", latency_ms=10, error="timeout")
        usage = tracker.get("nvidia")
        assert usage.failures == 1
        assert usage.failure_rate == 0.5

    def test_no_payload_is_ever_stored(self):
        tracker = UsageTracker()
        tracker.record("nvidia", latency_ms=5, model="m", error="boom")
        keys = set(tracker.snapshot()["nvidia"])
        assert "prompt" not in keys and "response" not in keys and "messages" not in keys

    def test_the_context_manager_times_a_failure_too(self):
        from intelligence.routing import usage as live

        live.reset()
        with pytest.raises(ValueError):
            with track("test-provider", "m"):
                raise ValueError("boom")
        recorded = live.get("test-provider")
        assert recorded.calls == 1
        assert recorded.failures == 1
        live.reset()

    def test_an_empty_tracker_reports_nothing_rather_than_zeroes(self):
        assert UsageTracker().snapshot() == {}
