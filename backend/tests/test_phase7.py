"""Phase 7: goal state, reasoning budget, plan validation, world state.

The recurring question in these tests is not "does the code run" but "does the
agent avoid doing unnecessary or incoherent things" — a skipped redundant step
and a rejected contradictory plan are the whole point of the phase.
"""

from __future__ import annotations

import pytest

from agent import conditions, evaluator, goal_manager, plan_validator, strategy, task_decomposer
from agent.conditions import ConditionVerdict
from agent.strategy import Approach
from agent.task_decomposer import Complexity
from agent.world_state import READ_ONLY_TOOLS, DesktopState, WorldModel
from app.config import settings


def desktop(**kwargs) -> DesktopState:
    """A DesktopState with sane defaults; override only what a test cares about."""
    import time

    base = {
        "active_application": "explorer.exe",
        "active_window_title": "Desktop",
        "open_windows": [],
        "running_processes": ["explorer", "svchost"],
        "browser": {"running": False, "tabs": [], "channel": ""},
        "capabilities": {"screenshot": True, "ui_automation": True, "ocr": False},
        "captured_at": time.monotonic(),
    }
    base.update(kwargs)
    return DesktopState(**base)


class TestComplexityClassification:
    @pytest.mark.parametrize(
        "request_text,fastpath,expected",
        [
            ("open notepad", 1, Complexity.TRIVIAL),
            ("take a screenshot", 1, Complexity.TRIVIAL),
            ("search google for python jobs", 3, Complexity.SIMPLE),
            ("open chrome and go to the docs page", None, Complexity.MODERATE),
        ],
    )
    def test_tiers(self, request_text, fastpath, expected):
        assert task_decomposer.classify(request_text, fastpath_steps=fastpath) is expected

    def test_synthesis_makes_it_complex(self):
        assert (
            task_decomposer.classify("open chrome and summarise the page", fastpath_steps=None)
            is Complexity.COMPLEX
        )

    def test_open_ended_synthesis_is_autonomous(self):
        assert (
            task_decomposer.classify("find three python jobs and compare their requirements")
            is Complexity.AUTONOMOUS
        )

    def test_a_fastpath_match_does_not_hide_synthesis(self):
        # The first clause matches a rule, but the request still asks for a
        # deliverable — rating it TRIVIAL would starve it of planning budget.
        result = task_decomposer.classify(
            "search google for python jobs and summarise the results", fastpath_steps=3
        )
        assert result is Complexity.COMPLEX

    def test_empty_request_is_trivial(self):
        assert task_decomposer.classify("") is Complexity.TRIVIAL

    def test_budgets_rise_with_complexity(self):
        tiers = [
            Complexity.TRIVIAL,
            Complexity.SIMPLE,
            Complexity.MODERATE,
            Complexity.COMPLEX,
            Complexity.AUTONOMOUS,
        ]
        budgets = [task_decomposer.budget_for(t) for t in tiers]
        assert [b.max_steps for b in budgets] == sorted(b.max_steps for b in budgets)

    def test_cheap_tiers_never_call_the_model(self):
        assert not task_decomposer.budget_for(Complexity.TRIVIAL).use_ai
        assert not task_decomposer.budget_for(Complexity.SIMPLE).use_ai
        assert task_decomposer.budget_for(Complexity.COMPLEX).use_ai

    def test_assess_returns_the_matching_budget(self):
        budget = task_decomposer.assess("open notepad", fastpath_steps=1)
        assert budget.complexity is Complexity.TRIVIAL


class TestGoalState:
    def plan(self):
        return [
            {"tool": "browser_open", "description": "Start the browser"},
            {"tool": "browser_navigate", "description": "Search"},
            {"tool": "browser_extract_results", "description": "Read results"},
        ]

    def test_fresh_goal_has_everything_remaining(self):
        state = goal_manager.build(goal="Find jobs", plan=self.plan())
        assert state.remaining == ["browser_opened", "browser_navigated", "browser_extract_resultsed"]
        assert state.completed == []
        assert state.progress == 0.0
        assert state.next_action == "Start the browser"

    def test_progress_tracks_settled_steps(self):
        state = goal_manager.build(
            goal="Find jobs",
            plan=self.plan(),
            completed_steps=[{"index": 0}, {"index": 1}],
        )
        assert len(state.completed) == 2
        assert state.remaining == ["browser_extract_resultsed"]
        assert state.progress == pytest.approx(2 / 3, abs=0.01)
        assert state.current.index == 2

    def test_failed_steps_are_separated_from_completed(self):
        state = goal_manager.build(
            goal="Find jobs", plan=self.plan(), failed_steps=[{"index": 1}]
        )
        assert state.failed == ["browser_navigated"]
        assert "browser_navigated" not in state.completed

    def test_skipped_counts_as_settled_not_failed(self):
        state = goal_manager.build(
            goal="Find jobs", plan=self.plan(), completed_steps=[{"index": 0, "skipped": True}]
        )
        assert state.completed == ["browser_opened"]
        assert state.failed == []

    def test_finished_goal_has_no_next_action(self):
        state = goal_manager.build(
            goal="Find jobs",
            plan=self.plan(),
            completed_steps=[{"index": i} for i in range(3)],
        )
        assert state.next_action == ""
        assert state.progress == 1.0

    def test_empty_plan_does_not_divide_by_zero(self):
        assert goal_manager.build(goal="nothing", plan=[]).progress == 0.0

    def test_serialises_the_shape_the_ui_expects(self):
        payload = goal_manager.build(goal="Find jobs", plan=self.plan()).to_dict()
        for key in ("goal", "status", "completed", "remaining", "failed", "next_action", "progress"):
            assert key in payload


class TestPlanValidation:
    def test_a_sound_plan_passes(self):
        report = plan_validator.validate(
            [
                {"tool": "browser_open", "parameters": {}},
                {"tool": "browser_navigate", "parameters": {"url": "https://example.com"}},
            ]
        )
        assert report.valid, report.summary()

    def test_unknown_tool_is_an_error(self):
        report = plan_validator.validate([{"tool": "run_shell", "parameters": {}}])
        assert not report.valid
        assert report.errors[0].code == "unknown_tool"

    def test_bad_parameters_are_caught_before_execution(self):
        report = plan_validator.validate([{"tool": "open_application", "parameters": {}}])
        assert not report.valid
        assert report.errors[0].code == "bad_parameters"

    def test_browser_step_without_a_session_is_a_missing_dependency(self):
        report = plan_validator.validate(
            [{"tool": "browser_navigate", "parameters": {"url": "https://example.com"}}]
        )
        assert not report.valid
        assert any(i.code == "missing_dependency" for i in report.errors)

    def test_contradictory_steps_are_rejected(self):
        report = plan_validator.validate(
            [
                {"tool": "open_application", "parameters": {"name": "chrome"}},
                {"tool": "close_application", "parameters": {"name": "chrome"}},
            ]
        )
        assert any(i.code == "contradiction" for i in report.errors)

    def test_closing_a_different_application_is_not_a_contradiction(self):
        report = plan_validator.validate(
            [
                {"tool": "open_application", "parameters": {"name": "chrome"}},
                {"tool": "close_application", "parameters": {"name": "notepad"}},
            ]
        )
        assert not any(i.code == "contradiction" for i in report.issues)

    def test_a_repeated_call_is_flagged_as_a_loop(self):
        step = {"tool": "take_screenshot", "parameters": {}}
        report = plan_validator.validate([step, {"tool": "observe_screen", "parameters": {}}] * 3)
        assert any(i.code == "repeated_step" for i in report.errors)

    def test_empty_plan_is_an_error(self):
        assert not plan_validator.validate([]).valid

    def test_over_long_plans_are_rejected(self):
        plan = [{"tool": "take_screenshot", "parameters": {}}] * (settings.max_steps + 1)
        report = plan_validator.validate(plan)
        assert any(i.code == "too_long" for i in report.errors)

    def test_redundant_observation_is_a_warning_not_an_error(self):
        report = plan_validator.validate(
            [
                {"tool": "observe_screen", "parameters": {}},
                {"tool": "observe_screen", "parameters": {}},
            ]
        )
        assert any(i.code == "redundant_step" for i in report.warnings)
        assert report.valid


class TestPreconditions:
    def test_opening_a_focused_application_is_skipped(self):
        state = desktop(active_application="chrome.exe", active_window_title="Google - Chrome")
        result = conditions.check("open_application", {"name": "chrome"}, state)
        assert result.verdict is ConditionVerdict.SKIP

    def test_opening_a_background_application_still_runs(self):
        # It is running but not focused: the step is still needed to bring it up.
        state = desktop(
            active_application="code.exe",
            active_window_title="nexus - VS Code",
            running_processes=["chrome", "code"],
        )
        result = conditions.check("open_application", {"name": "chrome"}, state)
        assert result.verdict is ConditionVerdict.SATISFIED

    def test_closing_something_not_running_is_skipped(self):
        result = conditions.check("close_application", {"name": "chrome"}, desktop())
        assert result.verdict is ConditionVerdict.SKIP

    def test_focusing_an_absent_window_is_blocked(self):
        state = desktop(open_windows=[{"title": "Untitled - Notepad", "process_name": "notepad.exe"}])
        result = conditions.check("focus_application", {"name": "chrome"}, state)
        assert result.verdict is ConditionVerdict.BLOCKED

    def test_browser_steps_need_a_session(self):
        result = conditions.check("browser_navigate", {"url": "https://x.com"}, desktop())
        assert result.verdict is ConditionVerdict.BLOCKED

    def test_browser_steps_run_once_a_session_exists(self):
        state = desktop(browser={"running": True, "tabs": [], "channel": "chrome"})
        result = conditions.check("browser_navigate", {"url": "https://x.com"}, state)
        assert result.verdict is ConditionVerdict.SATISFIED

    def test_opening_an_existing_browser_session_is_skipped(self):
        state = desktop(browser={"running": True, "tabs": [], "channel": "chrome"})
        assert conditions.check("browser_open", {}, state).verdict is ConditionVerdict.SKIP

    def test_a_tool_without_a_precondition_always_runs(self):
        assert not conditions.has_precondition("take_screenshot")
        assert conditions.check("take_screenshot", {}, desktop()).verdict is ConditionVerdict.SATISFIED

    def test_a_raising_condition_does_not_block_the_step(self, monkeypatch):
        def explode(params, state):
            raise RuntimeError("boom")

        monkeypatch.setitem(conditions.PRECONDITIONS, "take_screenshot", explode)
        assert conditions.check("take_screenshot", {}, desktop()).verdict is ConditionVerdict.SATISFIED

    def test_postconditions_are_not_reimplemented_here(self):
        # The verifier owns them; a second implementation would give two answers.
        assert conditions.postcondition_owner("open_application") == "automation.verifier"


class TestDesktopState:
    def test_process_matching_ignores_the_exe_suffix(self):
        state = desktop(running_processes=["chrome", "notepad"])
        assert state.is_process_running("chrome.exe")
        assert state.is_process_running("Chrome")
        assert not state.is_process_running("firefox")

    def test_focus_matches_process_or_title(self):
        state = desktop(active_application="chrome.exe", active_window_title="Gmail - Chrome")
        assert state.is_focused("chrome")
        assert state.is_focused("gmail")
        assert not state.is_focused("notepad")

    def test_window_lookup(self):
        state = desktop(open_windows=[{"title": "Untitled - Notepad", "process_name": "notepad.exe"}])
        assert state.window_for("notepad") is not None
        assert state.window_for("chrome") is None

    def test_empty_needle_never_matches(self):
        state = desktop(active_application="chrome.exe")
        assert not state.is_focused("")
        assert not state.is_process_running("")
        assert state.window_for("") is None


class TestWorldModelCaching:
    async def test_a_fresh_snapshot_is_reused(self, monkeypatch):
        model = WorldModel()
        calls = 0

        async def fake_collect():
            nonlocal calls
            calls += 1
            return desktop()

        monkeypatch.setattr(model, "_collect", fake_collect)
        await model.snapshot()
        await model.snapshot()
        assert calls == 1

    async def test_invalidation_forces_a_re_read(self, monkeypatch):
        model = WorldModel()
        calls = 0

        async def fake_collect():
            nonlocal calls
            calls += 1
            return desktop()

        monkeypatch.setattr(model, "_collect", fake_collect)
        await model.snapshot()
        model.invalidate("test")
        await model.snapshot()
        assert calls == 2

    async def test_expired_snapshots_are_re_read(self, monkeypatch):
        model = WorldModel()
        monkeypatch.setattr(settings, "world_state_ttl", 0.0)
        calls = 0

        async def fake_collect():
            nonlocal calls
            calls += 1
            return desktop()

        monkeypatch.setattr(model, "_collect", fake_collect)
        await model.snapshot()
        await model.snapshot()
        assert calls == 2

    def test_observation_tools_do_not_invalidate(self):
        model = WorldModel()
        model._state = desktop()  # noqa: SLF001
        model.invalidate_for_tool("take_screenshot")
        assert model.cached() is not None

    def test_acting_tools_invalidate(self):
        model = WorldModel()
        model._state = desktop()  # noqa: SLF001
        model.invalidate_for_tool("open_application")
        assert model.cached() is None

    def test_every_read_only_tool_is_real(self):
        # A typo here would silently make a mutating tool look read-only.
        from automation.registry import registry

        unknown = [t for t in READ_ONLY_TOOLS if not registry.has(t)]
        assert unknown == []


class TestStrategySelection:
    def test_dom_is_preferred_for_the_web(self, monkeypatch):
        monkeypatch.setattr(strategy, "_playwright_installed", lambda: True)
        decision = strategy.for_web(desktop())
        assert decision.approach is Approach.DOM
        assert not decision.degraded

    def test_falls_back_to_the_accessibility_tree(self, monkeypatch):
        monkeypatch.setattr(strategy, "_playwright_installed", lambda: False)
        decision = strategy.for_web(desktop())
        assert decision.approach is Approach.ACCESSIBILITY
        assert decision.degraded
        assert decision.rejected[0][0] == Approach.DOM.value

    def test_falls_back_to_pixels_last(self, monkeypatch):
        monkeypatch.setattr(strategy, "_playwright_installed", lambda: False)
        state = desktop(capabilities={"screenshot": True, "ui_automation": False, "ocr": True})
        assert strategy.for_web(state).approach is Approach.PIXELS

    def test_reports_when_nothing_is_available(self, monkeypatch):
        monkeypatch.setattr(strategy, "_playwright_installed", lambda: False)
        state = desktop(capabilities={"screenshot": False, "ui_automation": False, "ocr": False})
        decision = strategy.for_web(state)
        assert decision.approach is Approach.NONE
        assert not decision.available

    def test_ui_targeting_prefers_the_accessibility_tree(self):
        assert strategy.for_ui_target(desktop()).approach is Approach.ACCESSIBILITY

    def test_ui_targeting_needs_ocr_before_using_pixels(self):
        state = desktop(capabilities={"screenshot": True, "ui_automation": False, "ocr": False})
        decision = strategy.for_ui_target(state)
        assert decision.approach is Approach.NONE
        assert "OCR" in decision.rejected[-1][1]


class TestEvaluator:
    def test_a_clean_run_has_no_findings(self):
        result = evaluator.evaluate(
            status="completed",
            steps=[{"index": 0, "tool": "open_application", "success": True, "duration_ms": 400}],
        )
        assert result.succeeded
        assert result.findings == []
        assert result.efficiency == 1.0

    def test_failures_are_reported(self):
        result = evaluator.evaluate(
            status="failed",
            steps=[{"index": 0, "tool": "browser_open", "success": False, "error": "no playwright"}],
        )
        assert result.steps_failed == 1
        assert result.findings[0].code == "failed"

    def test_slow_steps_are_reported(self):
        result = evaluator.evaluate(
            status="completed",
            steps=[{"index": 0, "tool": "browser_navigate", "success": True, "duration_ms": 12_000}],
        )
        assert any(f.code == "slow" for f in result.findings)

    def test_repeated_work_is_reported(self):
        step = {"tool": "take_screenshot", "parameters": {}, "success": True}
        result = evaluator.evaluate(status="completed", steps=[step, step])
        assert any(f.code == "repeated" for f in result.findings)

    def test_skipped_steps_are_not_counted_as_failures(self):
        result = evaluator.evaluate(
            status="completed",
            steps=[{"index": 0, "tool": "open_application", "success": True, "skipped": True,
                    "message": "already open"}],
        )
        assert result.steps_failed == 0
        assert result.steps_skipped == 1

    def test_unverified_steps_are_reported(self):
        result = evaluator.evaluate(
            status="completed",
            steps=[
                {
                    "index": 0,
                    "tool": "mouse_click",
                    "success": True,
                    "verification": {"verdict": "uncertain", "reasoning": "no tree"},
                }
            ],
        )
        assert any(f.code == "unverified" for f in result.findings)

    def test_the_report_is_marked_advisory(self):
        # Nothing may treat self-critique as an instruction.
        assert evaluator.evaluate(status="completed", steps=[]).to_dict()["advisory_only"] is True
