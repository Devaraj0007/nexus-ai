"""Phase 2 additions: emergency stop, held keys, plan sanitisation, open_folder."""

from __future__ import annotations

import pytest

from ai.schemas import Intent, PlanStep, TaskPlan
from automation.registry import registry
from security.permissions import permission_broker


class TestPlanSanitisation:
    def test_consecutive_duplicate_steps_collapse(self):
        """A weak model emitted 29 identical browser_open calls; only one should survive."""
        steps = [PlanStep(tool="browser_open", parameters={}) for _ in range(29)]
        plan = TaskPlan(task="search", steps=steps)
        assert len(plan.steps) == 1

    def test_non_consecutive_repeats_are_kept(self):
        """Revisiting a tool later in a plan is legitimate and must not be stripped."""
        plan = TaskPlan(
            task="two screenshots",
            steps=[
                PlanStep(tool="take_screenshot", parameters={}),
                PlanStep(tool="open_application", parameters={"name": "notepad"}),
                PlanStep(tool="take_screenshot", parameters={}),
            ],
        )
        assert [s.tool for s in plan.steps] == [
            "take_screenshot",
            "open_application",
            "take_screenshot",
        ]

    def test_same_tool_different_parameters_is_not_a_duplicate(self):
        plan = TaskPlan(
            task="type twice",
            steps=[
                PlanStep(tool="type_text", parameters={"text": "one"}),
                PlanStep(tool="type_text", parameters={"text": "two"}),
            ],
        )
        assert len(plan.steps) == 2


class TestIntentEntityCoercion:
    def test_null_entity_does_not_fail_the_plan(self):
        """Models emit `null` for a slot they did not fill; that must not abort planning."""
        intent = Intent.model_validate({"goal": "open downloads", "entities": {"path": None}})
        assert intent.entities == {}

    def test_non_string_entities_are_stringified(self):
        intent = Intent.model_validate({"goal": "x", "entities": {"count": 3, "tags": ["a", "b"]}})
        assert intent.entities == {"count": "3", "tags": "a, b"}

    def test_entities_survive_when_valid(self):
        intent = Intent.model_validate({"goal": "x", "entities": {"app": "notepad"}})
        assert intent.entities == {"app": "notepad"}


class TestHeldKeys:
    def test_key_down_and_key_up_are_registered(self):
        assert registry.has("key_down")
        assert registry.has("key_up")

    def test_key_up_without_key_down_fails(self):
        """Releasing a key that was never held is an error, not a silent success."""
        import asyncio

        spec = registry.get("key_up")
        result = asyncio.run(spec.executor(spec.parse({"key": "shift"})))
        assert result.success is False
        assert "not currently held" in result.message

    def test_windows_key_cannot_be_held(self):
        from automation.registry import ToolError

        spec = registry.get("key_down")
        with pytest.raises((ToolError, ValueError)):
            spec.parse({"key": "win"})

    def test_release_all_keys_is_safe_when_none_held(self):
        import asyncio

        from automation.keyboard import held_keys, release_all_keys

        assert asyncio.run(release_all_keys()) == []
        assert held_keys() == set()


class TestEmergencyStop:
    def test_emergency_stop_reports_every_subsystem(self):
        """The stop must always answer, and say what it actually stopped."""
        import asyncio

        from agent.emergency import emergency_stop

        result = asyncio.run(emergency_stop("unit test"))
        assert result["stopped"] is True
        assert result["reason"] == "unit test"
        for key in ("tasks_cancelled", "keys_released", "browser_stopped", "voice_stopped"):
            assert key in result["detail"]

    def test_permission_broker_cancel_all_returns_a_count(self):
        import asyncio

        assert asyncio.run(permission_broker.cancel_all()) == 0


class TestOpenFolder:
    def test_open_folder_is_registered_and_safe(self):
        assert registry.has("open_folder")
        spec = registry.get("open_folder")
        assert int(spec.permission_level) == 0

    def test_open_folder_rejects_an_empty_request(self):
        import asyncio

        spec = registry.get("open_folder")
        result = asyncio.run(spec.executor(spec.parse({})))
        assert result.success is False

    def test_named_location_beats_a_hallucinated_path(self):
        """The planner supplied both a placeholder path and a location; the
        resolved location must win rather than the invented traversal."""
        import asyncio

        spec = registry.get("list_directory")
        result = asyncio.run(
            spec.executor(
                spec.parse({"path": r"C:\Users\username\Downloads\..", "location": "sandbox"})
            )
        )
        assert result.success is True
        assert "username" not in str(result.data.get("path", ""))
