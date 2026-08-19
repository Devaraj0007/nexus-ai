"""Structural validation of a plan, before anything runs.

This is **not** the security check. `security.policy_engine.validate_plan` asks
"is this allowed"; this asks "is this coherent" — will it fail on contradictory
steps, missing parameters, or a loop that burns the step budget. Both run, and
neither substitutes for the other: a plan can be perfectly safe and still
nonsense, which costs the user a minute of watching Chrome open and close.

Errors block execution. Warnings do not — a plan with a redundant screenshot is
worse than it needs to be, but refusing to run it would be worse still.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.config import settings
from automation.registry import ToolError, registry

log = logging.getLogger("nexus.plan_validator")

#: Tools that only observe. Repeating one back-to-back adds nothing.
_OBSERVERS = frozenset(
    {"take_screenshot", "observe_screen", "analyse_screen", "get_active_window", "get_system_info"}
)

#: A step repeated this many times with identical parameters is a loop, not a plan.
_REPEAT_LIMIT = 3


@dataclass
class PlanIssue:
    code: str
    message: str
    severity: str = "error"  # error | warning
    step_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "step_index": self.step_index,
        }


@dataclass
class ValidationReport:
    issues: list[PlanIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[PlanIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[PlanIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def valid(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        if self.valid and not self.warnings:
            return "plan is structurally sound"
        parts = []
        if self.errors:
            parts.append("; ".join(i.message for i in self.errors[:3]))
        elif self.warnings:
            parts.append("; ".join(i.message for i in self.warnings[:3]))
        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "summary": self.summary(),
            "errors": [i.to_dict() for i in self.errors],
            "warnings": [i.to_dict() for i in self.warnings],
        }


def validate(plan: list[dict[str, Any]]) -> ValidationReport:
    """Check a plan for the failures that are visible without running it."""
    report = ValidationReport()

    if not plan:
        report.issues.append(PlanIssue("empty_plan", "the plan has no steps"))
        return report

    if len(plan) > settings.max_steps:
        report.issues.append(
            PlanIssue(
                "too_long",
                f"the plan has {len(plan)} steps, over the limit of {settings.max_steps}",
            )
        )

    seen_signatures: dict[tuple[str, str], int] = {}
    browser_session_opened = False

    for index, raw in enumerate(plan):
        tool = str(raw.get("tool", "")).strip()
        parameters = raw.get("parameters") or {}

        # 1. The tool must exist.
        if not registry.has(tool):
            report.issues.append(
                PlanIssue("unknown_tool", f"step {index + 1}: no tool named '{tool}'", step_index=index)
            )
            continue

        # 2. Its parameters must satisfy the tool's own schema. Reusing
        # ToolSpec.parse means the plan is checked by exactly the code that will
        # reject it at execution time, not by a parallel guess at the schema.
        spec = registry.get(tool)
        try:
            spec.parse(parameters)
        except ToolError as exc:
            report.issues.append(
                PlanIssue("bad_parameters", f"step {index + 1}: {exc.message}", step_index=index)
            )
        except Exception as exc:  # noqa: BLE001 - a custom validator may raise anything
            report.issues.append(
                PlanIssue(
                    "bad_parameters",
                    f"step {index + 1}: parameters rejected by {tool} ({exc})",
                    step_index=index,
                )
            )

        # 3. Dependency: a browser step needs a session.
        if tool == "browser_open":
            browser_session_opened = True
        elif tool.startswith("browser_") and not browser_session_opened:
            report.issues.append(
                PlanIssue(
                    "missing_dependency",
                    f"step {index + 1}: {tool} runs before any browser_open",
                    step_index=index,
                )
            )

        # 4. Loops: the same call repeated across the plan.
        signature = (tool, repr(sorted(parameters.items())) if isinstance(parameters, dict) else "")
        seen_signatures[signature] = seen_signatures.get(signature, 0) + 1
        if seen_signatures[signature] == _REPEAT_LIMIT:
            report.issues.append(
                PlanIssue(
                    "repeated_step",
                    f"'{tool}' appears {_REPEAT_LIMIT} times with identical parameters",
                    step_index=index,
                )
            )

        # 5. Contradiction: undoing the previous step immediately.
        if index:
            previous = str(plan[index - 1].get("tool", ""))
            previous_params = plan[index - 1].get("parameters") or {}
            if _contradicts(previous, previous_params, tool, parameters):
                report.issues.append(
                    PlanIssue(
                        "contradiction",
                        f"step {index + 1}: {tool} immediately undoes {previous}",
                        step_index=index,
                    )
                )

            # 6. Redundancy: observing twice in a row changes nothing between.
            if tool in _OBSERVERS and previous == tool:
                report.issues.append(
                    PlanIssue(
                        "redundant_step",
                        f"step {index + 1}: {tool} repeats the previous observation",
                        severity="warning",
                        step_index=index,
                    )
                )

    return report


_OPPOSITES: dict[str, str] = {
    "open_application": "close_application",
    "browser_open": "browser_close",
    "browser_new_tab": "browser_close_tab",
}


def _contradicts(
    previous_tool: str,
    previous_params: dict[str, Any],
    tool: str,
    params: dict[str, Any],
) -> bool:
    """True when `tool` undoes `previous_tool` with nothing in between."""
    if _OPPOSITES.get(previous_tool) != tool:
        return False
    # Same target, or neither names one.
    previous_name = str(previous_params.get("name", "")).strip().lower()
    name = str(params.get("name", "")).strip().lower()
    return previous_name == name
