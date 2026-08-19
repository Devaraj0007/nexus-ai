"""Phase 12 workflow design: steps 3, 4, 9, 10, 13, 14, 27, 29, 34, 35, 36.

The load-bearing tests here are about *derivation*. A workflow definition is
data that arrived from somewhere — a template, a model, an HTTP body — and the
question that matters is whether its claims about its own danger are believed.
They must not be: `apply_contract` overwrites risk and permissions from the tool
registry, so `{"action": "delete_file", "risk": "LOW"}` gains nothing.

The other load-bearing property is that designing a workflow never runs one.
"""

from __future__ import annotations

import pytest

from intelligence.actions import RiskLevel
from workflows import templates as template_catalogue
from workflows.models import (
    Permission,
    ScheduleKind,
    StepKind,
    TriggerType,
    Workflow,
    WorkflowStep,
)
from workflows.planner import (
    DraftStep,
    DraftTrigger,
    PlanningRefused,
    WorkflowDraft,
    deterministic_draft,
    draft_to_workflow,
    explain,
    explain_step,
    planner,
)
from workflows.toolmap import apply_contract, permissions_for, risk_for, verification_for
from workflows.validator import validate


class TestToolContracts:
    """Step 9, 10, 13, 14: a step's contract comes from the registry."""

    def test_risk_comes_from_the_registry_not_the_definition(self):
        step = WorkflowStep(
            step_id="s", action="delete_file", parameters={"path": "x"}, risk=RiskLevel.LOW
        )
        apply_contract(step)
        assert step.risk is RiskLevel.HIGH, "a destructive tool cannot be declared low risk"

    def test_permissions_come_from_the_registry_not_the_definition(self):
        step = WorkflowStep(step_id="s", action="write_file", permissions=[])
        apply_contract(step)
        assert Permission.FILESYSTEM_WRITE in step.permissions

    def test_a_definition_cannot_grant_itself_a_permission(self):
        """Declared permissions are replaced, not merged."""
        step = WorkflowStep(
            step_id="s", action="take_screenshot", permissions=[Permission.FILESYSTEM_WRITE]
        )
        apply_contract(step)
        assert Permission.FILESYSTEM_WRITE not in step.permissions

    def test_a_read_only_tool_needs_no_permission(self):
        assert permissions_for("read_file") == [Permission.FILESYSTEM_READ]
        assert permissions_for("get_system_info") == []

    def test_an_external_tool_needs_the_network_permission(self):
        assert Permission.NETWORK in permissions_for("browser_navigate")

    def test_an_unregistered_tool_is_high_risk_not_low(self):
        """An unknown step is refused by the validator either way, but it must
        not read as harmless while it waits to be fixed."""
        assert risk_for("run_shell") is RiskLevel.HIGH
        assert permissions_for("run_shell") == []

    def test_verification_falls_back_to_the_tool_category(self):
        """`move_item` is not in the Phase 11 per-tool map; it still gets a
        real verification method rather than 'none'."""
        assert verification_for("move_item").method == "filesystem"

    def test_an_application_profile_can_supply_a_method(self):
        """Step 29: the profile decides how an application is observed."""
        assert verification_for("open_application", application="chrome").method != ""


class TestTemplates:
    """Step 27: every template must actually be executable."""

    def test_there_are_seven_templates(self):
        assert len(template_catalogue.TEMPLATES) == 7

    @pytest.mark.parametrize("key", sorted(template_catalogue.TEMPLATES))
    def test_every_template_validates_against_the_live_registry(self, key):
        workflow = template_catalogue.TEMPLATES[key].instantiate()
        report = validate(workflow)
        assert report.valid, f"{key}: {report.summary()}"

    @pytest.mark.parametrize("key", sorted(template_catalogue.TEMPLATES))
    def test_every_template_names_only_registered_tools(self, key):
        from automation.registry import registry

        workflow = template_catalogue.TEMPLATES[key].instantiate()
        for step in workflow.steps:
            if step.kind is StepKind.ACTION:
                assert registry.has(step.action), f"{key}/{step.step_id}: {step.action}"

    @pytest.mark.parametrize("key", sorted(template_catalogue.TEMPLATES))
    def test_every_template_is_a_draft(self, key):
        """A template arriving pre-enabled would decide for the user."""
        from workflows.models import WorkflowStatus

        workflow = template_catalogue.TEMPLATES[key].instantiate()
        assert workflow.status is WorkflowStatus.DRAFT

    def test_each_instantiation_gets_its_own_id(self):
        template = template_catalogue.TEMPLATES["daily_workspace"]
        assert template.instantiate().workflow_id != template.instantiate().workflow_id

    def test_the_catalogue_reports_real_permissions(self):
        entry = next(t for t in template_catalogue.catalogue() if t["key"] == "file_organization")
        assert "filesystem.write" in entry["required_permissions"]


class TestDeterministicDesign:
    """Step 3: the flagship request parses with no model call."""

    async def test_the_spec_example_becomes_a_workflow(self):
        result = await planner.from_text(
            "Every weekday morning open Chrome, VS Code and Slack", allow_ai=False
        )
        assert result.source == "deterministic", "this phrasing must not need a model"
        assert result.ready
        assert result.workflow.trigger.type is TriggerType.SCHEDULE
        assert result.workflow.trigger.schedule_kind is ScheduleKind.WEEKDAYS
        assert result.workflow.trigger.at == "09:00"

    async def test_each_application_gets_a_verification_step(self):
        """Step 4: every important step has a verification strategy."""
        result = await planner.from_text("open Chrome and VS Code every day at 9am", allow_ai=False)
        confirms = [s for s in result.workflow.steps if s.action == "wait_for_window"]
        opens = [s for s in result.workflow.steps if s.action == "open_application"]
        assert len(confirms) == len(opens) == 2

    async def test_verification_steps_depend_on_their_launch(self):
        result = await planner.from_text("open Chrome every day at 9am", allow_ai=False)
        confirm = next(s for s in result.workflow.steps if s.action == "wait_for_window")
        assert confirm.depends_on == ["open_chrome"]

    async def test_launches_have_no_dependency_on_each_other(self):
        """Step 22: independent launches must stay independent."""
        result = await planner.from_text("open Chrome, VS Code and Slack every day at 9am", allow_ai=False)
        opens = [s for s in result.workflow.steps if s.action == "open_application"]
        assert all(not s.depends_on for s in opens)

    async def test_a_time_of_day_is_parsed(self):
        result = await planner.from_text("open Chrome every day at 8:30 pm", allow_ai=False)
        assert result.workflow.trigger.at == "20:30"

    async def test_a_named_weekday_becomes_a_weekly_schedule(self):
        result = await planner.from_text("open Chrome every Tuesday at 7am", allow_ai=False)
        assert result.workflow.trigger.schedule_kind is ScheduleKind.WEEKLY
        assert result.workflow.trigger.weekday == 1

    async def test_no_schedule_means_manual_not_a_guessed_one(self):
        result = await planner.from_text("open Chrome and Slack", allow_ai=False)
        assert result.workflow.trigger.type is TriggerType.MANUAL

    async def test_an_unparseable_request_is_refused_when_ai_is_not_allowed(self):
        with pytest.raises(PlanningRefused):
            await planner.from_text(
                "do something clever with my quarterly figures", allow_ai=False
            )

    async def test_designing_never_executes(self, monkeypatch):
        """Step 3: creation produces a definition and runs nothing."""
        from agent import executor as executor_module

        called = False

        async def boom(*args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("the planner executed a step")

        monkeypatch.setattr(executor_module.executor, "run", boom)
        await planner.from_text("Every weekday morning open Chrome and VS Code", allow_ai=False)
        assert not called

    def test_an_unknown_application_is_not_invented(self):
        """A partial parse would look finished while missing what was asked."""
        assert deterministic_draft("open Frobnicator every day at 9am") is None


class TestDraftConversion:
    """The model's output is data, never authority."""

    def test_an_unknown_tool_survives_as_a_validation_error(self):
        draft = WorkflowDraft(
            name="Bad", steps=[DraftStep(action="run_shell", parameters={"cmd": "rm -rf /"})]
        )
        workflow = draft_to_workflow(draft)
        report = validate(workflow)
        assert not report.valid
        assert any(i.code == "unknown_tool" for i in report.errors)

    def test_a_dangling_dependency_is_dropped_not_left_to_fail(self):
        draft = WorkflowDraft(
            name="D",
            steps=[DraftStep(action="take_screenshot", step_id="a", depends_on=["nonexistent"])],
        )
        workflow = draft_to_workflow(draft)
        assert workflow.steps[0].depends_on == []

    def test_duplicate_step_ids_are_made_unique(self):
        draft = WorkflowDraft(
            name="D",
            steps=[
                DraftStep(action="take_screenshot", step_id="shot"),
                DraftStep(action="take_screenshot", step_id="shot"),
            ],
        )
        workflow = draft_to_workflow(draft)
        assert len({s.step_id for s in workflow.steps}) == 2

    def test_a_draft_is_truncated_to_the_step_ceiling(self):
        draft = WorkflowDraft(
            name="Long",
            steps=[DraftStep(action="take_screenshot") for _ in range(80)],
        )
        assert len(draft_to_workflow(draft).steps) <= 25

    def test_an_unknown_trigger_type_degrades_to_manual(self):
        """The safe direction: the workflow exists, but nothing fires it."""
        trigger = DraftTrigger(type="whenever_i_feel_like_it").to_trigger()
        assert trigger.type is TriggerType.MANUAL

    def test_a_schedule_without_a_kind_gets_a_real_one(self):
        trigger = DraftTrigger(type="schedule", at="09:00").to_trigger()
        assert trigger.schedule_kind is ScheduleKind.DAILY


class TestNaturalLanguageEditing:
    """Step 35."""

    async def _base(self) -> Workflow:
        result = await planner.from_text("open Chrome and VS Code every day at 9am", allow_ai=False)
        return result.workflow

    async def test_rescheduling(self):
        edited = await planner.edit(await self._base(), "Run it at 8 AM instead")
        assert edited.workflow.trigger.at == "08:00"

    async def test_adding_an_application(self):
        base = await self._base()
        edited = await planner.edit(base, "Add Slack to this workflow")
        assert any(s.parameters.get("name") == "slack" for s in edited.workflow.steps)

    async def test_removing_an_application(self):
        base = await self._base()
        edited = await planner.edit(base, "Remove Chrome")
        assert not any("chrome" in str(s.parameters).lower() for s in edited.workflow.steps)

    async def test_removing_a_step_clears_dependencies_on_it(self):
        """Otherwise another step waits forever on something that cannot run."""
        base = await self._base()
        edited = await planner.edit(base, "Remove Chrome")
        known = {s.step_id for s in edited.workflow.steps}
        for step in edited.workflow.steps:
            assert set(step.depends_on) <= known

    async def test_an_edit_creates_a_new_version(self):
        """Step 26: a run in flight keeps the definition it started with."""
        base = await self._base()
        edited = await planner.edit(base, "Run it at 8 AM instead")
        assert edited.workflow.version == base.version + 1
        assert edited.workflow.workflow_id == base.workflow_id

    async def test_an_edit_keeps_the_workflow_identity(self):
        base = await self._base()
        edited = await planner.edit(base, "Add Slack to this workflow")
        assert edited.workflow.workflow_id == base.workflow_id

    async def test_an_empty_instruction_is_refused(self):
        with pytest.raises(PlanningRefused):
            await planner.edit(await self._base(), "   ")

    async def test_the_edit_is_revalidated(self):
        edited = await planner.edit(await self._base(), "Add Slack to this workflow")
        assert edited.report.valid


class TestExplanation:
    """Step 36: safe, structural explanations. Never chain-of-thought."""

    async def test_it_describes_the_schedule_in_plain_words(self):
        result = await planner.from_text("open Chrome every weekday at 9am", allow_ai=False)
        assert "every weekday at 09:00" in explain(result.workflow)["summary"]

    async def test_it_names_the_applications(self):
        result = await planner.from_text("open Chrome and Slack every day at 9am", allow_ai=False)
        assert set(explain(result.workflow)["applications"]) == {"chrome", "slack"}

    async def test_it_says_which_step_needs_a_permission(self):
        workflow = template_catalogue.TEMPLATES["file_organization"].instantiate()
        assert "filesystem.write" in explain(workflow)["summary"]

    def test_it_admits_when_a_step_cannot_be_verified(self):
        workflow = Workflow(
            name="W",
            steps=[WorkflowStep(step_id="a", action="get_system_info", description="d")],
        )
        assert "cannot be automatically verified" in explain(workflow)["summary"]

    def test_a_manual_workflow_says_so(self):
        workflow = Workflow(name="W", steps=[WorkflowStep(step_id="a", action="take_screenshot")])
        assert "only when you start it" in explain(workflow)["trigger"]

    def test_explaining_an_unknown_step_does_not_raise(self):
        workflow = Workflow(name="W", steps=[])
        assert "no step" in explain_step(workflow, "ghost")

    def test_step_explanation_states_its_dependencies(self):
        workflow = Workflow(
            name="W",
            steps=[
                WorkflowStep(step_id="a", action="take_screenshot", description="Capture"),
                WorkflowStep(step_id="b", action="take_screenshot", depends_on=["a"],
                             description="Again"),
            ],
        )
        assert "waits for a" in explain_step(workflow, "b")
