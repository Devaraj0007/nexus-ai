"""AI layer: structured output handling and graceful failure."""

from __future__ import annotations

import pytest

from ai.nvidia_client import AIResponseError, extract_json
from ai.schemas import Intent, IntentKind, PlanStep, RecoveryPlan, TaskPlan, Verification


class TestJSONExtraction:
    def test_plain_object(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_fenced_json(self):
        assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_unlabelled_fence(self):
        assert extract_json('```\n{"a": 1}\n```') == {"a": 1}

    def test_prose_around_object(self):
        raw = 'Sure! Here is the plan:\n{"task": "x", "steps": []}\nHope that helps.'
        assert extract_json(raw)["task"] == "x"

    def test_reasoning_block_stripped(self):
        raw = '<think>let me consider</think>{"task": "y"}'
        assert extract_json(raw)["task"] == "y"

    def test_braces_inside_strings_do_not_break_scanning(self):
        raw = 'noise {"text": "a } b { c", "n": 1} tail'
        parsed = extract_json(raw)
        assert parsed["n"] == 1
        assert parsed["text"] == "a } b { c"

    def test_nested_objects(self):
        raw = '{"steps": [{"tool": "x", "parameters": {"a": {"b": 1}}}]}'
        assert extract_json(raw)["steps"][0]["parameters"]["a"]["b"] == 1

    @pytest.mark.parametrize("raw", ["", "   ", "no json here", "{unclosed"])
    def test_invalid_input_raises(self, raw):
        with pytest.raises(AIResponseError):
            extract_json(raw)


class TestSchemas:
    def test_plan_step_requires_a_tool(self):
        with pytest.raises(Exception):
            PlanStep.model_validate({"parameters": {}})

    def test_plan_step_rejects_non_object_parameters(self):
        with pytest.raises(Exception):
            PlanStep.model_validate({"tool": "x", "parameters": "not-an-object"})

    def test_unknown_fields_are_ignored(self):
        step = PlanStep.model_validate(
            {"tool": "take_screenshot", "parameters": {}, "rogue_field": "ignored"}
        )
        assert not hasattr(step, "rogue_field")

    def test_intent_defaults_are_safe(self):
        intent = Intent.model_validate({})
        assert intent.kind is IntentKind.COMPLEX_TASK
        assert 0.0 <= intent.confidence <= 1.0

    def test_confidence_is_bounded(self):
        with pytest.raises(Exception):
            Intent.model_validate({"confidence": 5.0})

    def test_verification_defaults_to_uncertain(self):
        assert Verification.model_validate({}).verdict.value == "uncertain"

    def test_recovery_defaults_to_asking(self):
        assert RecoveryPlan.model_validate({}).strategy.value == "ask_user"

    def test_task_plan_round_trip(self):
        plan = TaskPlan.model_validate(
            {
                "task": "demo",
                "steps": [{"tool": "take_screenshot", "parameters": {}}],
            }
        )
        assert plan.tool_names() == ["take_screenshot"]
        assert plan.to_dicts()[0]["tool"] == "take_screenshot"


class TestProviderFailure:
    async def test_planner_reports_missing_key_clearly(self, monkeypatch):
        from ai.nvidia_client import AIUnavailable
        from ai.planner import Planner
        from app.config import settings

        monkeypatch.setattr(settings, "nvidia_api_key", "")
        planner = Planner()
        with pytest.raises(AIUnavailable):
            await planner.understand("do something open-ended and unusual")

    async def test_reasoner_falls_back_without_a_provider(self, monkeypatch):
        from ai.reasoning import Reasoner
        from app.config import settings

        monkeypatch.setattr(settings, "nvidia_api_key", "")
        reasoner = Reasoner()
        result = await reasoner.summarise(
            request="x", status="completed", steps=[{"tool": "a", "success": True}]
        )
        assert result.speech  # a usable sentence, not an exception

    async def test_verification_trusts_deterministic_evidence(self, monkeypatch):
        from ai.reasoning import Reasoner
        from ai.schemas import VerificationVerdict
        from app.config import settings

        monkeypatch.setattr(settings, "nvidia_api_key", "")
        reasoner = Reasoner()
        hard = Verification(verdict=VerificationVerdict.PASS, confidence=1.0, evidence="folder exists")
        out = await reasoner.verify(
            step=PlanStep(tool="create_folder"),
            result={"success": True},
            observation=None,
            deterministic=hard,
        )
        assert out.verdict is VerificationVerdict.PASS
        assert out.evidence == "folder exists"
