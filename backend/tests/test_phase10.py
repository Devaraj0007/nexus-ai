"""Phase 10: error catalog, diagnostics, and the summarisation budget."""

from __future__ import annotations

from agent.nodes import _plain_summary
from agent.state import TaskStatus
from app import diagnostics
from app.diagnostics import CheckResult, Level, Report
from app.errors import (
    AIError,
    NexusError,
    PolicyError,
    catalog,
    from_exception,
)


class TestErrorCatalog:
    def test_every_entry_has_the_four_required_fields(self):
        for entry in catalog():
            assert entry["code"]
            assert isinstance(entry["recoverable"], bool)
            assert entry["user_message"]
            assert entry["class"]

    def test_codes_are_unique(self):
        codes = [e["code"] for e in catalog()]
        assert len(codes) == len(set(codes))

    def test_a_policy_refusal_is_never_recoverable(self):
        """Marking a refusal retryable is how a retry loop grinds at security."""
        assert PolicyError.recoverable is False

    def test_an_ai_outage_is_recoverable(self):
        assert AIError.recoverable is True

    def test_known_exceptions_are_mapped(self):
        from ai.nvidia_client import AIUnavailable

        mapped = from_exception(AIUnavailable("no key"))
        assert mapped.code == "ai_error"
        assert mapped.recoverable

    def test_a_policy_violation_maps_to_a_refusal(self):
        from security.policy_engine import PolicyViolation

        mapped = from_exception(PolicyViolation("blocked"))
        assert mapped.code == "policy_blocked"
        assert not mapped.recoverable

    def test_unknown_exceptions_default_to_not_recoverable(self):
        """Retrying something we do not understand is how a loop starts."""
        mapped = from_exception(ValueError("who knows"))
        assert not mapped.recoverable
        assert "ValueError" in mapped.message

    def test_a_nexus_error_passes_through_unchanged(self):
        original = AIError("boom")
        assert from_exception(original) is original

    def test_user_messages_carry_no_internals(self):
        for entry in catalog():
            message = entry["user_message"]
            assert "Traceback" not in message
            assert "Exception" not in message
            assert len(message) < 120

    def test_detail_is_serialisable(self):
        import json

        json.dumps(NexusError("x", detail={"a": 1}).to_dict())


class TestDiagnostics:
    async def test_python_check_is_real(self):
        result = await diagnostics.check_python()
        assert result.level is Level.OK
        assert result.facts["version"]

    async def test_configuration_check_refuses_to_leak_a_key(self, monkeypatch):
        """The check must fail if a secret ever reaches the public payload."""
        from app.config import settings

        # Patched on the class: pydantic settings instances reject attributes
        # that are not declared fields.
        monkeypatch.setattr(
            type(settings), "public_dict", lambda self: {"nvidia_model": "nvapi-secret-leaked"}
        )
        result = await diagnostics.check_configuration()
        assert result.level is Level.FAIL
        assert "secret" in result.detail

    async def test_tool_registry_check_counts_real_tools(self):
        result = await diagnostics.check_tool_registry()
        assert result.level is Level.OK
        assert result.facts["tools"] > 0

    async def test_memory_check_round_trips_a_signature(self):
        result = await diagnostics.check_memory()
        assert result.level is Level.OK

    async def test_a_check_that_raises_becomes_a_failure_not_a_crash(self, monkeypatch):
        async def explode() -> CheckResult:
            raise RuntimeError("boom")

        monkeypatch.setattr(diagnostics, "CHECKS", [("boom", explode)])
        report = await diagnostics.run()
        assert not report.ready
        assert report.failures[0].detail.startswith("the check itself failed")

    async def test_only_filters_the_run(self):
        report = await diagnostics.run(["python"])
        assert len(report.results) == 1
        assert report.results[0].name == "Python"

    def test_warnings_do_not_block_readiness(self):
        """A machine without Tesseract is a smaller Nexus, not a broken one."""
        report = Report(results=[CheckResult("OCR", Level.WARN, "no engine")])
        assert report.ready
        assert report.status == "READY (with warnings)"

    def test_a_failure_blocks_readiness(self):
        report = Report(results=[CheckResult("Dependencies", Level.FAIL, "missing fastapi")])
        assert not report.ready
        assert report.status == "NOT READY"

    def test_unknown_is_never_reported_as_ok(self):
        report = Report(results=[CheckResult("Something", Level.UNKNOWN, "could not check")])
        assert report.status == "READY"  # not blocking
        assert report.results[0].level is not Level.OK

    def test_the_rendered_report_names_every_check(self):
        report = Report(
            results=[CheckResult("Python", Level.OK, "3.13"), CheckResult("OCR", Level.WARN, "none")]
        )
        rendered = report.render()
        assert "Python" in rendered and "OCR" in rendered

    def test_every_registered_check_is_callable(self):
        for name, fn in diagnostics.CHECKS:
            assert name and callable(fn)


class TestModelNullFields:
    """Regression: a model emitting `null` for an unset optional string.

    Observed live during a real browser task — the recovery planner returned
    `"question": null`, the schema rejected the whole object, and recovery fell
    back to its generic path at exactly the moment a real plan mattered. The
    codebase had already learned this lesson once for `Intent.entities`.
    """

    def test_recovery_plan_accepts_a_null_question(self):
        from ai.schemas import RecoveryPlan

        plan = RecoveryPlan.model_validate(
            {"strategy": "retry", "diagnosis": "transient", "question": None}
        )
        assert plan.question == ""

    def test_recovery_plan_accepts_a_null_diagnosis(self):
        from ai.schemas import RecoveryPlan

        assert RecoveryPlan.model_validate({"strategy": "abort", "diagnosis": None}).diagnosis == ""

    def test_plan_step_accepts_null_description_and_expectation(self):
        from ai.schemas import PlanStep

        step = PlanStep.model_validate(
            {"tool": "take_screenshot", "description": None, "expectation": None}
        )
        assert step.description == "" and step.expectation == ""

    def test_a_whole_plan_survives_one_null_field(self):
        from ai.schemas import TaskPlan

        plan = TaskPlan.model_validate(
            {
                "task": "do the thing",
                "steps": [{"tool": "take_screenshot", "description": None}],
            }
        )
        assert len(plan.steps) == 1

    def test_real_strings_are_untouched(self):
        from ai.schemas import RecoveryPlan

        plan = RecoveryPlan.model_validate({"strategy": "ask_user", "question": "Which tab?"})
        assert plan.question == "Which tab?"


class TestSummarisationBudget:
    """The optimisation that took deterministic tasks from ~10.9s to ~0.33s."""

    def test_a_completed_task_reports_its_last_step(self):
        final = _plain_summary(
            TaskStatus.COMPLETED.value,
            [{"tool": "take_screenshot", "success": True, "message": "Captured the screen"}],
            "",
        )
        assert "Captured the screen" in final.speech

    def test_skipped_steps_are_mentioned_not_hidden(self):
        final = _plain_summary(
            TaskStatus.COMPLETED.value,
            [
                {"tool": "open_application", "success": True, "skipped": True, "message": "already open"},
                {"tool": "take_screenshot", "success": True, "message": "Captured"},
            ],
            "",
        )
        assert "Skipped 1 step" in final.detail

    def test_a_failure_reports_the_reason(self):
        final = _plain_summary(
            TaskStatus.FAILED.value,
            [{"tool": "open_application", "success": False, "error": "not installed"}],
            "not installed",
        )
        assert "not installed" in final.speech

    def test_a_cancellation_says_so(self):
        final = _plain_summary(TaskStatus.CANCELLED.value, [], "")
        assert "cancelled" in final.speech.lower()

    def test_an_empty_task_still_produces_speech(self):
        assert _plain_summary(TaskStatus.COMPLETED.value, [], "").speech

    def test_speech_stays_short_enough_to_say_aloud(self):
        final = _plain_summary(
            TaskStatus.COMPLETED.value,
            [{"tool": "x", "success": True, "message": "y" * 900}],
            "",
        )
        assert len(final.speech) <= 300
