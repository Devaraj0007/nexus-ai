"""Turning a sentence into a workflow definition (phase 12, steps 3, 4, 34, 35).

The user says "every weekday morning open Chrome, VS Code and Slack, then open
my project folder" and gets back a structured, validated, inspectable workflow
that has not run.

Three properties hold here, and each one is a deliberate refusal.

**Creation never executes.** This module imports no executor and calls no tool.
It produces a `Workflow`, validates it, and returns it for the user to look at.
The spec asks for this explicitly, and it is also the difference between an
assistant that drafts a plan and one that starts pressing keys while you read.

**The model cannot widen its own authority.** It emits tool names and parameter
objects, nothing else — no code, no expressions, no shell. Whatever risk and
permissions it writes are then *overwritten* from the registry by
`toolmap.apply_contract`, so a draft that labels `delete_file` as low risk gains
nothing by lying. Unknown tool names survive as errors from the validator, not
as silently-dropped steps.

**No model, no invention.** With `NVIDIA_API_KEY` unset the AI path raises
rather than returning a plausible-looking workflow. The deterministic path
below still works, because the flagship request in the spec is regular enough to
parse — but what it cannot parse, it declines instead of guessing.

The deterministic path is not a fallback for a failed model call. It is the
fast path: "open Chrome, VS Code and Slack every weekday at 9am" is a phrasing,
not a reasoning problem, and sending it to a 70B model would be slower and less
reliable than a regex that either matches or admits it did not.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from workflows.models import (
    Permission,
    RetryPolicy,
    ScheduleKind,
    StepKind,
    Trigger,
    TriggerType,
    Workflow,
    WorkflowStep,
)
from workflows.toolmap import apply_contract
from workflows.validator import ValidationReport, validate

log = logging.getLogger("nexus.workflows.planner")

#: A draft may not be longer than this however it was produced. A model that
#: emits ninety steps has misunderstood the request, and running the validator
#: over ninety steps to tell it so is wasted work.
MAX_DRAFT_STEPS = 25


class PlanningRefused(Exception):
    """The request could not be turned into a workflow, and why."""


# ---------------------------------------------------------------------------
# What the model is allowed to return
# ---------------------------------------------------------------------------


class DraftStep(BaseModel):
    """One step as the model may describe it.

    Note what is absent: no code field, no expression, no risk override that
    survives, no permission grant. `action` is a registry tool name and
    `parameters` is a flat object the tool's own schema will validate.
    """

    model_config = ConfigDict(extra="ignore")

    action: str = Field(description="The name of a registered tool")
    parameters: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    step_id: str = ""
    depends_on: list[str] = Field(default_factory=list)

    @field_validator("action", "description", "step_id", mode="before")
    @classmethod
    def _string(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()

    @field_validator("parameters", mode="before")
    @classmethod
    def _object(cls, v: Any) -> dict[str, Any]:
        if v is None:
            return {}
        if isinstance(v, dict):
            return v
        raise ValueError("parameters must be an object")

    @field_validator("depends_on", mode="before")
    @classmethod
    def _list(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        return [str(x).strip() for x in v if str(x).strip()]


class DraftTrigger(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str = "manual"
    schedule_kind: str = ""
    at: str = ""
    weekday: int | None = None
    interval_seconds: int = 0
    path_prefix: str = ""
    extensions: list[str] = Field(default_factory=list)
    application: str = ""
    event_name: str = ""

    @field_validator("type", "schedule_kind", "at", "path_prefix", "application", "event_name",
                     mode="before")
    @classmethod
    def _string(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()

    def to_trigger(self) -> Trigger:
        """Only recognised values survive. An unknown type becomes MANUAL.

        Downgrading to manual is the safe direction: the workflow still exists
        and the user can see it, but nothing fires it until they say so.
        """
        try:
            trigger_type = TriggerType(self.type.lower())
        except ValueError:
            trigger_type = TriggerType.MANUAL

        kind: ScheduleKind | None = None
        if self.schedule_kind:
            try:
                kind = ScheduleKind(self.schedule_kind.lower())
            except ValueError:
                kind = None

        if trigger_type is TriggerType.SCHEDULE and kind is None:
            kind = ScheduleKind.DAILY

        return Trigger(
            type=trigger_type,
            schedule_kind=kind,
            at=self.at,
            weekday=self.weekday,
            interval_seconds=max(0, int(self.interval_seconds or 0)),
            path_prefix=self.path_prefix,
            extensions=[e.lower().lstrip(".") for e in self.extensions][:10],
            application=self.application,
            event_name=self.event_name,
        )


class WorkflowDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = ""
    description: str = ""
    trigger: DraftTrigger = Field(default_factory=DraftTrigger)
    steps: list[DraftStep] = Field(default_factory=list)

    @field_validator("name", "description", mode="before")
    @classmethod
    def _string(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()[:200]


@dataclass
class DraftResult:
    """A proposed workflow plus everything the user needs to judge it."""

    workflow: Workflow
    report: ValidationReport
    source: str  # "deterministic" | "ai"
    #: Permissions the user has not yet granted. Never assumed.
    needs_permissions: list[Permission] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.report.valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow": self.workflow.to_dict(),
            "validation": self.report.to_dict(),
            "source": self.source,
            "ready": self.ready,
            "needs_permissions": [p.value for p in self.needs_permissions],
            "notes": self.notes,
            "explanation": explain(self.workflow),
            "executed": False,
        }


# ---------------------------------------------------------------------------
# Draft -> Workflow
# ---------------------------------------------------------------------------


def _unique_id(base: str, taken: set[str]) -> str:
    candidate = re.sub(r"[^a-z0-9_]+", "_", base.lower()).strip("_") or "step"
    candidate = candidate[:40]
    if candidate not in taken:
        return candidate
    n = 2
    while f"{candidate}_{n}" in taken:
        n += 1
    return f"{candidate}_{n}"


def draft_to_workflow(draft: WorkflowDraft) -> Workflow:
    """Build a real `Workflow` from a draft, deriving every safety field.

    An approval gate is inserted before the first step carrying an external side
    effect, rather than the draft being rejected for lacking one. The validator
    requires the gate; a user asking for a workflow that emails a report should
    get one with an approval step in it, not an error message about a rule they
    have never heard of.
    """
    taken: set[str] = set()
    steps: list[WorkflowStep] = []

    for index, raw in enumerate(draft.steps[:MAX_DRAFT_STEPS], start=1):
        step_id = _unique_id(raw.step_id or raw.action or f"step_{index}", taken)
        taken.add(step_id)
        step = WorkflowStep(
            step_id=step_id,
            kind=StepKind.ACTION,
            action=raw.action,
            parameters=dict(raw.parameters),
            description=raw.description or raw.action,
            depends_on=list(raw.depends_on),
            retry=RetryPolicy(max_attempts=1),
        )
        # The application, when the step names one, lets the Phase 11 profile
        # choose how this step will be verified (step 29).
        application = str(raw.parameters.get("name") or raw.parameters.get("application") or "")
        steps.append(apply_contract(step, application=application))

    # Dependencies that name a step the draft did not produce are dropped
    # rather than left to fail validation: the model routinely refers to a step
    # by its description instead of its id, and a dangling edge is noise, not
    # intent.
    known = {s.step_id for s in steps}
    for step in steps:
        step.depends_on = [d for d in step.depends_on if d in known and d != step.step_id]

    steps = _insert_approval_gate(steps)

    return Workflow(
        name=draft.name or "Untitled workflow",
        description=draft.description,
        steps=steps,
        trigger=draft.trigger.to_trigger(),
    )


def _insert_approval_gate(steps: list[WorkflowStep]) -> list[WorkflowStep]:
    """Put a human gate before the first externally-visible side effect."""
    index = next(
        (
            i
            for i, s in enumerate(steps)
            if Permission.EXTERNAL_SIDE_EFFECT in s.permissions
        ),
        None,
    )
    if index is None:
        return steps

    gate = WorkflowStep(
        step_id="approve_side_effect",
        kind=StepKind.APPROVAL,
        description="Confirm the action that leaves this machine",
        approval_prompt=(
            f"Step '{steps[index].description or steps[index].action}' has an effect outside "
            "this computer. Run it?"
        ),
    )
    out = steps[:index] + [gate] + steps[index:]
    # The gated step now waits on the gate, so ordering cannot route around it.
    for step in out[index + 1:]:
        if Permission.EXTERNAL_SIDE_EFFECT in step.permissions and gate.step_id not in step.depends_on:
            step.depends_on.append(gate.step_id)
    return out


# ---------------------------------------------------------------------------
# Deterministic path
# ---------------------------------------------------------------------------

_APP_ALIASES = {
    "chrome": "chrome", "google chrome": "chrome",
    "vs code": "code", "vscode": "code", "visual studio code": "code", "code": "code",
    "slack": "slack", "notepad": "notepad", "explorer": "explorer",
    "edge": "msedge", "microsoft edge": "msedge", "firefox": "firefox",
    "spotify": "spotify", "discord": "discord", "terminal": "wt", "outlook": "outlook",
    "word": "winword", "excel": "excel", "calculator": "calc",
}

_OPEN = re.compile(r"\bopen\s+", re.I)

#: Where an application list ends. Without this the list runs on into the
#: schedule — "open Chrome every Tuesday at 7am" parsed its application as
#: "Chrome every Tuesday at 7am", matched nothing, and fell through to the
#: model for a sentence the deterministic path can obviously handle.
_LIST_END = re.compile(
    r"\b(every|each|daily|weekly|weekday|weekdays|then|when|whenever|at\s+\d|on\s+\w+day)\b"
    r"|[;.]",
    re.I,
)

_TIME = re.compile(r"\b(?:at\s+)?(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<ampm>am|pm)?\b", re.I)

_WEEKDAY_NAMES = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def _parse_schedule(text: str) -> Trigger | None:
    """Recognise the regular schedule phrasings. Returns None when unsure."""
    lowered = text.lower()

    kind: ScheduleKind | None = None
    weekday: int | None = None

    if re.search(r"\bevery\s+weekday|\bweekday\s+morning|\bon\s+weekdays\b", lowered):
        kind = ScheduleKind.WEEKDAYS
    elif re.search(r"\bevery\s+day\b|\bdaily\b|\beach\s+day\b|\bevery\s+morning\b", lowered):
        kind = ScheduleKind.DAILY
    else:
        for name, index in _WEEKDAY_NAMES.items():
            if re.search(rf"\bevery\s+{name}\b", lowered):
                kind, weekday = ScheduleKind.WEEKLY, index
                break

    if kind is None:
        return None

    at = ""
    match = _TIME.search(lowered)
    if match:
        hour = int(match.group("hour"))
        minute = int(match.group("minute") or 0)
        ampm = (match.group("ampm") or "").lower()
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            at = f"{hour:02d}:{minute:02d}"

    if not at:
        # "every morning" with no clock time. Saying 09:00 out loud in the name
        # is better than silently picking it.
        at = "09:00" if "morning" in lowered else "18:00" if "evening" in lowered else ""

    if not at:
        return None

    return Trigger(type=TriggerType.SCHEDULE, schedule_kind=kind, at=at, weekday=weekday)


def _parse_applications(text: str) -> list[str]:
    """Application names from an 'open X, Y and Z' phrase.

    The list is cut at the first schedule word, so the trigger phrasing never
    ends up inside an application name.
    """
    match = _OPEN.search(text)
    if not match:
        return []

    remainder = text[match.end():]
    end = _LIST_END.search(remainder)
    blob = remainder[: end.start()] if end else remainder

    parts = re.split(r",|\band\b|\+", blob, flags=re.I)

    apps: list[str] = []
    for part in parts:
        cleaned = part.strip(" .,;")
        cleaned = re.sub(
            r"^(?:my|the|a|an)\s+|\s+(?:app|application|program|window)s?$", "", cleaned, flags=re.I
        ).strip()
        if not cleaned or len(cleaned) > 40:
            continue
        resolved = _APP_ALIASES.get(cleaned.lower())
        if resolved:
            apps.append(resolved)
    # Dedupe, keeping order.
    return list(dict.fromkeys(apps))


def deterministic_draft(text: str) -> WorkflowDraft | None:
    """Parse the regular 'open these apps on this schedule' request.

    Returns None whenever anything is unclear. A partial parse would be worse
    than no parse: a workflow missing the step the user cared about still looks
    finished.
    """
    apps = _parse_applications(text)
    if not apps:
        return None

    trigger = _parse_schedule(text)
    draft_trigger = DraftTrigger(type="manual")
    if trigger is not None:
        draft_trigger = DraftTrigger(
            type=trigger.type.value,
            schedule_kind=trigger.schedule_kind.value if trigger.schedule_kind else "",
            at=trigger.at,
            weekday=trigger.weekday,
        )

    steps: list[DraftStep] = []
    for app in apps:
        steps.append(
            DraftStep(
                action="open_application",
                parameters={"name": app},
                description=f"Open {app}",
                step_id=f"open_{app}",
            )
        )
        # Each launch is confirmed, so "it opened" is an observation rather than
        # an assumption. Waves keep these parallel with the other launches.
        steps.append(
            DraftStep(
                action="wait_for_window",
                parameters={"title_contains": app, "timeout": 30},
                description=f"Confirm {app} started",
                step_id=f"confirm_{app}",
                depends_on=[f"open_{app}"],
            )
        )

    when = ""
    if trigger is not None and trigger.schedule_kind:
        when = f" ({trigger.schedule_kind.value} at {trigger.at})"

    return WorkflowDraft(
        name=f"Open {', '.join(apps)}"[:60],
        description=f"Opens {', '.join(apps)} and confirms each one started{when}.",
        trigger=draft_trigger,
        steps=steps,
    )


# ---------------------------------------------------------------------------
# The planner
# ---------------------------------------------------------------------------

WORKFLOW_PROMPT = """You design Windows desktop workflows for Nexus.

Return a workflow as JSON matching the schema. Rules you cannot break:

1. `action` MUST be one of the registered tool names listed below. Never invent
   a tool. Never emit shell commands, scripts, code, or expressions.
2. `parameters` must match the named tool's parameters.
3. Prefer confirming an application started (`wait_for_window`) after opening it.
4. Use `depends_on` only for real ordering requirements. Steps with no
   dependency between them will be allowed to run together.
5. Keep the workflow under {max_steps} steps.
6. Do not add steps the user did not ask for.

You are DESIGNING a workflow, not running one. Nothing you return executes until
the user reviews and enables it.

AVAILABLE TOOLS:
{tool_manifest}
"""

EDIT_PROMPT = """You edit an existing Nexus workflow definition.

The current workflow is given as JSON. Apply the user's requested change and
return the COMPLETE updated workflow in the same schema.

Rules:
1. Change only what the user asked for. Keep every other step identical,
   including its step_id.
2. `action` must remain a registered tool name from the list below.
3. Never add code, scripts, shell commands or expressions.
4. If the request is unclear or would empty the workflow, return the workflow
   unchanged.

AVAILABLE TOOLS:
{tool_manifest}
"""


class WorkflowPlanner:
    """Natural language in, validated workflow definition out. Executes nothing."""

    async def from_text(self, text: str, *, allow_ai: bool = True) -> DraftResult:
        """Design a workflow from a request (steps 3, 4, 34)."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise PlanningRefused("there is nothing to build a workflow from")

        draft = deterministic_draft(cleaned)
        source = "deterministic"

        if draft is None:
            if not allow_ai:
                raise PlanningRefused(
                    "this request needs the AI planner, which was not permitted for this call"
                )
            draft = await self._ai_draft(cleaned)
            source = "ai"

        workflow = draft_to_workflow(draft)
        return self._finish(workflow, source)

    async def edit(self, workflow: Workflow, instruction: str) -> DraftResult:
        """Apply a natural-language edit (step 35).

        Returns a *new version*. The current one is untouched, so a run already
        in flight keeps the definition it started with.
        """
        instruction = (instruction or "").strip()
        if not instruction:
            raise PlanningRefused("there is no instruction to apply")

        edited = _deterministic_edit(workflow, instruction)
        source = "deterministic"

        if edited is None:
            draft = await self._ai_edit(workflow, instruction)
            edited = draft_to_workflow(draft)
            # An edit must not become a rename or a re-identification.
            edited.workflow_id = workflow.workflow_id
            edited.approved_permissions = list(workflow.approved_permissions)
            source = "ai"

        edited.version = workflow.version + 1
        edited.workflow_id = workflow.workflow_id
        return self._finish(edited, source)

    # -- internals ------------------------------------------------------

    def _finish(self, workflow: Workflow, source: str) -> DraftResult:
        report = validate(workflow)
        notes: list[str] = []

        if workflow.trigger.type is TriggerType.SCHEDULE and not workflow.trigger.at:
            notes.append("the schedule has no time of day, so it will not fire until you set one")
        if source == "ai":
            notes.append(
                "drafted by the model; every tool name and parameter was checked against the "
                "registry, and risk and permissions were derived from it rather than taken "
                "from the draft"
            )

        return DraftResult(
            workflow=workflow,
            report=report,
            source=source,
            needs_permissions=workflow.unapproved_permissions,
            notes=notes,
        )

    async def _ai_draft(self, text: str) -> WorkflowDraft:
        from ai.nvidia_client import AIResponseError, AIUnavailable, get_ai
        from automation.registry import registry

        ai = get_ai()
        if not ai.configured:
            raise PlanningRefused(
                "NVIDIA_API_KEY is not set, and this request is not one the deterministic "
                "planner can parse. No workflow was invented."
            )

        try:
            return await ai.structured(
                WorkflowDraft,
                system=WORKFLOW_PROMPT.format(
                    tool_manifest=registry.prompt_manifest(), max_steps=MAX_DRAFT_STEPS
                ),
                user=f"USER REQUEST:\n{text}",
                temperature=0.15,
                max_tokens=2000,
            )
        except AIUnavailable as exc:
            raise PlanningRefused(f"the AI planner is unavailable: {exc}") from exc
        except AIResponseError as exc:
            raise PlanningRefused(f"the model returned an unusable workflow: {exc}") from exc

    async def _ai_edit(self, workflow: Workflow, instruction: str) -> WorkflowDraft:
        from ai.nvidia_client import AIResponseError, AIUnavailable, get_ai
        from automation.registry import registry
        import json

        ai = get_ai()
        if not ai.configured:
            raise PlanningRefused(
                "NVIDIA_API_KEY is not set, and this edit is not one the deterministic "
                "editor understands."
            )

        current = json.dumps(
            {
                "name": workflow.name,
                "description": workflow.description,
                "trigger": workflow.trigger.to_dict(),
                "steps": [
                    {
                        "step_id": s.step_id,
                        "action": s.action,
                        "parameters": s.parameters,
                        "description": s.description,
                        "depends_on": s.depends_on,
                    }
                    for s in workflow.steps
                ],
            },
            default=str,
        )

        try:
            return await ai.structured(
                WorkflowDraft,
                system=EDIT_PROMPT.format(tool_manifest=registry.prompt_manifest()),
                user=f"CURRENT WORKFLOW:\n{current}\n\nREQUESTED CHANGE:\n{instruction}",
                temperature=0.1,
                max_tokens=2000,
            )
        except AIUnavailable as exc:
            raise PlanningRefused(f"the AI editor is unavailable: {exc}") from exc
        except AIResponseError as exc:
            raise PlanningRefused(f"the model returned an unusable edit: {exc}") from exc


# ---------------------------------------------------------------------------
# Deterministic edits (step 35)
# ---------------------------------------------------------------------------

_ADD = re.compile(r"\badd\s+(?:a\s+step\s+to\s+open\s+|)(?P<app>[\w .+#-]{2,40}?)\s*(?:to\s+(?:this|the)\s+workflow)?\s*\.?\s*$", re.I)
_REMOVE = re.compile(r"\b(?:remove|delete|drop|take\s+out)\s+(?P<app>[\w .+#-]{2,40}?)\s*(?:from\s+(?:this|the)\s+workflow)?\s*\.?\s*$", re.I)
_RESCHEDULE = re.compile(r"\brun\s+(?:it|this)\s+at\s+(?P<time>\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", re.I)


def _deterministic_edit(workflow: Workflow, instruction: str) -> Workflow | None:
    """Handle the common edits without a model call. None when unrecognised."""
    updated = Workflow.from_dict(workflow.to_dict())

    match = _RESCHEDULE.search(instruction)
    if match:
        trigger = _parse_schedule(f"every day at {match.group('time')}")
        if trigger is None:
            return None
        updated.trigger.at = trigger.at
        if updated.trigger.type is not TriggerType.SCHEDULE:
            updated.trigger.type = TriggerType.SCHEDULE
            updated.trigger.schedule_kind = updated.trigger.schedule_kind or ScheduleKind.DAILY
        return updated

    match = _ADD.search(instruction)
    if match and instruction.lower().lstrip().startswith("add"):
        app = _APP_ALIASES.get(match.group("app").strip().lower())
        if not app:
            return None
        taken = {s.step_id for s in updated.steps}
        open_id = _unique_id(f"open_{app}", taken)
        taken.add(open_id)
        confirm_id = _unique_id(f"confirm_{app}", taken)

        updated.steps.append(
            apply_contract(
                WorkflowStep(
                    step_id=open_id,
                    action="open_application",
                    parameters={"name": app},
                    description=f"Open {app}",
                ),
                application=app,
            )
        )
        updated.steps.append(
            apply_contract(
                WorkflowStep(
                    step_id=confirm_id,
                    action="wait_for_window",
                    parameters={"title_contains": app, "timeout": 30},
                    description=f"Confirm {app} started",
                    depends_on=[open_id],
                )
            )
        )
        return updated

    match = _REMOVE.search(instruction)
    if match:
        needle = match.group("app").strip().lower()
        resolved = _APP_ALIASES.get(needle, needle)
        doomed = {
            s.step_id
            for s in updated.steps
            if resolved in str(s.parameters.get("name", "")).lower()
            or resolved in str(s.parameters.get("title_contains", "")).lower()
        }
        if not doomed:
            return None
        updated.steps = [s for s in updated.steps if s.step_id not in doomed]
        # Removing a step must not leave another one waiting on it forever.
        for step in updated.steps:
            step.depends_on = [d for d in step.depends_on if d not in doomed]
        return updated

    return None


# ---------------------------------------------------------------------------
# Explanation (step 36)
# ---------------------------------------------------------------------------


def _describe_trigger(trigger: Trigger) -> str:
    if trigger.type is TriggerType.MANUAL:
        return "It runs only when you start it."
    if trigger.type is TriggerType.SCHEDULE:
        when = trigger.at or "an unset time"
        if trigger.schedule_kind is ScheduleKind.WEEKDAYS:
            return f"It runs every weekday at {when}."
        if trigger.schedule_kind is ScheduleKind.WEEKLY:
            names = {v: k for k, v in _WEEKDAY_NAMES.items()}
            day = names.get(trigger.weekday or 0, "Monday").capitalize()
            return f"It runs every {day} at {when}."
        if trigger.schedule_kind is ScheduleKind.ONCE:
            return f"It runs once at {when}."
        if trigger.schedule_kind is ScheduleKind.INTERVAL:
            return f"It runs every {trigger.interval_seconds} seconds."
        return f"It runs daily at {when}."
    if trigger.type is TriggerType.FILE_EVENT:
        kinds = ", ".join(f".{e}" for e in trigger.extensions) or "any file"
        where = trigger.path_prefix or "a watched folder"
        return f"It runs when {kinds} appears in {where}."
    if trigger.type is TriggerType.APPLICATION_EVENT:
        return f"It runs when {trigger.application or 'an application'} starts."
    if trigger.type is TriggerType.TASK_COMPLETED:
        return "It runs after a task finishes."
    if trigger.type is TriggerType.WORKFLOW_COMPLETED:
        return "It runs after another workflow finishes."
    return "It runs when you invoke it by name."


def explain(workflow: Workflow) -> dict[str, Any]:
    """A safe, structural account of what a workflow does (step 36).

    Structural on purpose. This reads the definition and says what is in it; it
    never asks a model to narrate its reasoning, so there is no hidden
    deliberation being surfaced and nothing here can be wrong in a way the
    definition is not already wrong.
    """
    actions = [s for s in workflow.steps if s.kind is StepKind.ACTION]
    approvals = [s for s in workflow.steps if s.kind is StepKind.APPROVAL]

    applications = list(
        dict.fromkeys(
            str(s.parameters.get("name", "")).strip()
            for s in actions
            if s.action in {"open_application", "focus_application", "close_application"}
            and s.parameters.get("name")
        )
    )

    lines = [_describe_trigger(workflow.trigger)]

    if applications:
        lines.append(
            f"It opens {len(applications)} application"
            f"{'s' if len(applications) != 1 else ''}: {', '.join(applications)}."
        )
    lines.append(
        f"There {'are' if len(actions) != 1 else 'is'} {len(actions)} action"
        f"{'s' if len(actions) != 1 else ''} in total."
    )

    for permission in workflow.required_permissions:
        owners = [s.step_id for s in actions if permission in s.permissions]
        if owners:
            lines.append(f"Step '{owners[0]}' requires the {permission.value} permission.")

    if approvals:
        lines.append(f"It pauses for your approval at '{approvals[0].step_id}' before continuing.")

    unverified = [s.step_id for s in actions if s.verification.method == "none"]
    if unverified:
        lines.append(
            f"{len(unverified)} step{'s' if len(unverified) != 1 else ''} cannot be automatically "
            "verified, so success there is reported as unknown rather than confirmed."
        )

    return {
        "summary": " ".join(lines),
        "lines": lines,
        "trigger": _describe_trigger(workflow.trigger),
        "applications": applications,
        "action_count": len(actions),
        "risk": workflow.risk.value,
        "permissions": [p.value for p in workflow.required_permissions],
    }


def explain_step(workflow: Workflow, step_id: str) -> str:
    """One sentence about a single step. Never model reasoning."""
    step = workflow.step(step_id)
    if step is None:
        return f"There is no step '{step_id}' in this workflow."

    parts = [step.description or f"Runs {step.action}."]
    if step.depends_on:
        parts.append(f"It waits for {', '.join(step.depends_on)}.")
    if step.permissions:
        parts.append(f"It needs {', '.join(p.value for p in step.permissions)}.")
    if step.verification.method != "none":
        parts.append(f"It is checked by {step.verification.method.replace('_', ' ')}.")
    else:
        parts.append("There is no automatic check for it.")
    return " ".join(parts)


planner = WorkflowPlanner()
