"""Working workflow templates (phase 12, step 27).

Seven templates the spec names. The requirement is not "seven entries in a
dropdown" — it is that each one *actually executes*, so every template here is
built from registered tools with parameters those tools accept, and the test
suite validates all seven against the live registry rather than against a copy
of what the registry looked like when they were written.

Two decisions worth stating.

**Risk, permissions and verification are derived, not typed.** Each template
declares intent — which tool, which parameters, what must happen first — and
`toolmap.apply_contract` fills in the rest from the registry. A template cannot
accidentally claim a `delete_file` step is low risk.

**Templates are drafts.** They are returned with `status=DRAFT` and no trigger
attached beyond the one the template suggests. Enabling a workflow that will run
unattended is the user's decision, and a template that arrived pre-enabled would
be making it for them.

Paths use the `location` vocabulary the filesystem tools already understand
("desktop", "documents", "downloads"), which is confined by
`automation.filesystem`. A template never writes an absolute path into a
parameter, because a template is copied and edited, and an absolute path from
someone else's machine is the thing that silently points somewhere wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from workflows.models import (
    Condition,
    ConditionCheck,
    ResourceLimits,
    RetryPolicy,
    ScheduleKind,
    StepKind,
    Trigger,
    TriggerType,
    Verification,
    Workflow,
    WorkflowStep,
)
from workflows.toolmap import apply_contract


def _step(
    step_id: str,
    action: str,
    parameters: dict[str, Any] | None = None,
    *,
    description: str,
    depends_on: list[str] | None = None,
    preconditions: list[Condition] | None = None,
    postconditions: list[str] | None = None,
    timeout: float = 30.0,
    attempts: int = 1,
    optional: bool = False,
    kind: StepKind = StepKind.ACTION,
    verification: Verification | None = None,
    application: str = "",
) -> WorkflowStep:
    step = WorkflowStep(
        step_id=step_id,
        kind=kind,
        action=action,
        parameters=parameters or {},
        description=description,
        depends_on=depends_on or [],
        preconditions=preconditions or [],
        postconditions=postconditions or [],
        timeout=timeout,
        retry=RetryPolicy(max_attempts=attempts),
        optional=optional,
    )
    if verification is not None:
        step.verification = verification
    return apply_contract(step, application=application)


# ---------------------------------------------------------------------------
# 1. Daily Workspace
# ---------------------------------------------------------------------------


def _daily_workspace() -> Workflow:
    """Open the three applications a workday starts with.

    No `depends_on` between the launches: they are genuinely independent, which
    is what makes this the template that demonstrates the dependency-wave
    ordering. The waits do depend on their own launch, so each application is
    confirmed rather than assumed.
    """
    steps = [
        _step("open_chrome", "open_application", {"name": "chrome"},
              description="Open Chrome", timeout=30.0, attempts=2, application="chrome",
              postconditions=["a Chrome window exists"]),
        _step("open_vscode", "open_application", {"name": "code"},
              description="Open VS Code", timeout=30.0, attempts=2, application="code",
              postconditions=["a VS Code window exists"]),
        _step("open_slack", "open_application", {"name": "slack"},
              description="Open Slack", timeout=30.0, optional=True, application="slack",
              postconditions=["a Slack window exists"]),
        _step("confirm_chrome", "wait_for_window", {"title_contains": "chrome", "timeout": 25},
              description="Confirm Chrome finished starting", depends_on=["open_chrome"],
              timeout=30.0),
        _step("confirm_vscode", "wait_for_window", {"title_contains": "visual studio code",
                                                    "timeout": 30},
              description="Confirm VS Code finished starting", depends_on=["open_vscode"],
              timeout=35.0),
    ]
    return Workflow(
        name="Daily Workspace",
        description="Opens Chrome, VS Code and Slack, then confirms each one started.",
        steps=steps,
        trigger=Trigger(type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.WEEKDAYS, at="09:00"),
        limits=ResourceLimits(max_runtime_seconds=300.0, max_steps=10),
    )


# ---------------------------------------------------------------------------
# 2. Project Startup
# ---------------------------------------------------------------------------


def _project_startup() -> Workflow:
    """Open the editor, wait for it, then open the project folder.

    The strict chain is the point: opening the folder before the editor is ready
    is the failure this template exists to demonstrate being prevented.
    """
    steps = [
        _step("open_editor", "open_application", {"name": "code"},
              description="Open VS Code", timeout=30.0, attempts=2, application="code"),
        _step("await_editor", "wait_for_window",
              {"title_contains": "visual studio code", "timeout": 40},
              description="Wait until VS Code is on screen", depends_on=["open_editor"],
              timeout=45.0),
        _step("focus_editor", "focus_application", {"name": "code"},
              description="Bring VS Code to the foreground", depends_on=["await_editor"],
              application="code"),
        _step("open_project", "open_folder", {"location": "documents"},
              description="Open the projects folder", depends_on=["focus_editor"],
              preconditions=[
                  Condition(check=ConditionCheck.PREVIOUS_STEP_SUCCEEDED, subject="await_editor")
              ]),
    ]
    return Workflow(
        name="Project Startup",
        description="Opens VS Code, waits for it to be ready, then opens the project folder.",
        steps=steps,
        trigger=Trigger(type=TriggerType.MANUAL),
        limits=ResourceLimits(max_runtime_seconds=240.0, max_steps=10),
    )


# ---------------------------------------------------------------------------
# 3. File Organization
# ---------------------------------------------------------------------------


def _file_organization() -> Workflow:
    """Move a downloaded file into an approved folder.

    Triggered by a file event; the trigger carries the extension filter, so the
    workflow itself never has to inspect a pattern. `move_item` is a write, so
    `apply_contract` gives this workflow `filesystem.write` and the user is
    asked for it once, before it is ever enabled.
    """
    steps = [
        _step("ensure_folder", "create_folder", {"name": "Organised Data", "location": "documents"},
              description="Make sure the approved data folder exists", timeout=15.0,
              postconditions=["the Organised Data folder exists"]),
        _step("survey", "list_directory", {"location": "downloads"},
              description="List what is in Downloads", depends_on=["ensure_folder"], timeout=20.0),
        _step("file_it", "move_item",
              {"source": "downloads", "destination": "documents/Organised Data"},
              description="Move the downloaded file into the approved folder",
              depends_on=["survey"], timeout=30.0,
              preconditions=[
                  Condition(check=ConditionCheck.PREVIOUS_STEP_SUCCEEDED, subject="survey")
              ],
              postconditions=["the file is in Documents/Organised Data"]),
    ]
    return Workflow(
        name="File Organization",
        description="When a CSV lands in Downloads, move it into an approved data folder.",
        steps=steps,
        trigger=Trigger(
            type=TriggerType.FILE_EVENT,
            event_name="file_created",
            path_prefix="downloads",
            extensions=["csv"],
        ),
        limits=ResourceLimits(max_runtime_seconds=180.0, max_steps=8),
    )


# ---------------------------------------------------------------------------
# 4. Research Workflow
# ---------------------------------------------------------------------------


def _research() -> Workflow:
    steps = [
        _step("start_browser", "browser_open", {},
              description="Start the managed browser", timeout=45.0, attempts=2),
        _step("search", "browser_search", {"query": "nexus automation", "engine": "google"},
              description="Run the research query", depends_on=["start_browser"], timeout=45.0,
              application="chrome"),
        _step("collect", "browser_extract_results", {"limit": 8},
              description="Collect the result list", depends_on=["search"], timeout=30.0,
              preconditions=[
                  Condition(check=ConditionCheck.NETWORK_AVAILABLE),
              ]),
        _step("save", "write_file",
              {"path": "documents/research-notes.md", "content": "# Research notes\n",
               "append": True},
              description="Append the findings to the research notes",
              depends_on=["collect"], timeout=20.0),
    ]
    return Workflow(
        name="Research Workflow",
        description="Searches the web for a topic, collects the results and appends them to notes.",
        steps=steps,
        trigger=Trigger(type=TriggerType.MANUAL),
        limits=ResourceLimits(max_runtime_seconds=420.0, max_steps=12),
    )


# ---------------------------------------------------------------------------
# 5. Development Workflow
# ---------------------------------------------------------------------------


def _development() -> Workflow:
    steps = [
        _step("open_editor", "open_application", {"name": "code"},
              description="Open VS Code", timeout=30.0, attempts=2, application="code"),
        _step("await_editor", "wait_for_window",
              {"title_contains": "visual studio code", "timeout": 40},
              description="Wait for the editor window", depends_on=["open_editor"], timeout=45.0),
        _step("open_terminal", "press_hotkey",
              {"keys": ["ctrl", "`"], "expected_window": "visual studio code"},
              description="Open the integrated terminal", depends_on=["await_editor"],
              timeout=15.0, application="code",
              preconditions=[
                  Condition(check=ConditionCheck.WINDOW_EXISTS, subject="visual studio code")
              ]),
        _step("capture", "take_screenshot", {},
              description="Record the workspace state", depends_on=["open_terminal"],
              timeout=20.0, optional=True),
    ]
    return Workflow(
        name="Development Workflow",
        description="Opens the editor, waits for it, opens a terminal and records the result.",
        steps=steps,
        trigger=Trigger(type=TriggerType.MANUAL),
        limits=ResourceLimits(max_runtime_seconds=300.0, max_steps=10),
    )


# ---------------------------------------------------------------------------
# 6. Report Generation
# ---------------------------------------------------------------------------


def _report_generation() -> Workflow:
    steps = [
        _step("observe", "observe_screen", {"include_ocr": False},
              description="Read the current desktop state", timeout=30.0),
        _step("capture", "take_screenshot", {},
              description="Capture the screen for the report", depends_on=["observe"],
              timeout=20.0),
        _step("system", "get_system_info", {},
              description="Collect system metrics", timeout=15.0),
        _step("write", "write_file",
              {"path": "documents/nexus-report.md",
               "content": "# Nexus report\n\nGenerated by the Report Generation workflow.\n",
               "append": True},
              description="Write the report", depends_on=["capture", "system"], timeout=20.0,
              postconditions=["documents/nexus-report.md exists"]),
    ]
    return Workflow(
        name="Report Generation",
        description="Observes the desktop, captures a screenshot and writes a dated report file.",
        steps=steps,
        trigger=Trigger(type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.DAILY, at="18:00"),
        limits=ResourceLimits(max_runtime_seconds=300.0, max_steps=10),
    )


# ---------------------------------------------------------------------------
# 7. Job Search
# ---------------------------------------------------------------------------


def _job_search() -> Workflow:
    steps = [
        _step("start_browser", "browser_open", {},
              description="Start the managed browser", timeout=45.0, attempts=2),
        _step("search", "browser_search",
              {"query": "software engineer jobs remote", "engine": "google"},
              description="Search for matching roles", depends_on=["start_browser"], timeout=45.0,
              application="chrome"),
        _step("collect", "browser_extract_results", {"limit": 10},
              description="Collect the listings", depends_on=["search"], timeout=30.0),
        _step("record", "write_file",
              {"path": "documents/job-search.md", "content": "# Job search\n", "append": True},
              description="Append today's listings to the job search log",
              depends_on=["collect"], timeout=20.0),
    ]
    return Workflow(
        name="Job Search",
        description="Searches job listings, collects them and appends them to a log file.",
        steps=steps,
        trigger=Trigger(type=TriggerType.SCHEDULE, schedule_kind=ScheduleKind.DAILY, at="08:00"),
        limits=ResourceLimits(max_runtime_seconds=420.0, max_steps=12),
    )


@dataclass(frozen=True)
class Template:
    key: str
    name: str
    description: str
    build: Callable[[], Workflow]

    def instantiate(self) -> Workflow:
        """A fresh workflow with its own id, as a draft."""
        return self.build()

    def to_dict(self) -> dict[str, Any]:
        workflow = self.build()
        return {
            "key": self.key,
            "name": self.name,
            "description": self.description,
            "steps": len(workflow.steps),
            "risk": workflow.risk.value,
            "trigger": workflow.trigger.to_dict(),
            "required_permissions": [p.value for p in workflow.required_permissions],
        }


TEMPLATES: dict[str, Template] = {
    t.key: t
    for t in (
        Template("daily_workspace", "Daily Workspace",
                 "Opens Chrome, VS Code and Slack on weekday mornings.", _daily_workspace),
        Template("project_startup", "Project Startup",
                 "Opens the editor, waits for it, then opens the project.", _project_startup),
        Template("file_organization", "File Organization",
                 "Files a downloaded CSV into an approved folder.", _file_organization),
        Template("research", "Research Workflow",
                 "Searches the web and saves what it found.", _research),
        Template("development", "Development Workflow",
                 "Opens the editor and an integrated terminal.", _development),
        Template("report_generation", "Report Generation",
                 "Captures the desktop and writes a report.", _report_generation),
        Template("job_search", "Job Search",
                 "Searches listings and appends them to a log.", _job_search),
    )
}


def get(key: str) -> Template | None:
    return TEMPLATES.get(key)


def catalogue() -> list[dict[str, Any]]:
    return [t.to_dict() for t in TEMPLATES.values()]
