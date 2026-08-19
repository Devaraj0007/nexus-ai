"""Workflow validation (phase 12, steps 11, 14, 22, 23, 39).

A workflow is checked *before* it can be enabled, because the alternative is
discovering at 9am on a Tuesday that step 4 names a tool that does not exist.

The checks split into three kinds, and the distinction matters:

**Structural** — does it reference real tools, do dependencies resolve, is the
graph acyclic. These are errors: the workflow cannot run.

**Safety** — unbounded loops, limits above the ceiling, high-risk steps with no
verification, approval missing before an external side effect. Also errors.
A workflow that can loop forever is not a workflow with a bug, it is a hazard.

**Advisory** — a step with no verification, a long timeout, an empty
description. Warnings: worth saying, not worth refusing.

This is deliberately separate from the policy engine, which keeps deciding
whether an *action* is allowed. This asks whether the *definition* is coherent
and bounded. Both run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from intelligence.actions import RiskLevel
from workflows.models import (
    MAX_LOOP_ITERATIONS,
    MAX_PARALLEL,
    MAX_RETRIES_PER_STEP,
    MAX_RUNTIME_SECONDS,
    MAX_STEPS,
    ConditionCheck,
    Permission,
    StepKind,
    Workflow,
    WorkflowStep,
)

#: Steps at or above this risk must say how they will be verified.
VERIFY_RISK_FLOOR = RiskLevel.MEDIUM

#: Permissions whose steps must be preceded by an approval gate (step 15).
APPROVAL_REQUIRED = frozenset({Permission.EXTERNAL_SIDE_EFFECT})


@dataclass
class Issue:
    code: str
    message: str
    severity: str = "error"  # error | warning
    step_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "step_id": self.step_id,
        }


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def valid(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        if self.valid and not self.warnings:
            return "workflow is valid"
        source = self.errors or self.warnings
        return "; ".join(i.message for i in source[:3])

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "summary": self.summary(),
            "errors": [i.to_dict() for i in self.errors],
            "warnings": [i.to_dict() for i in self.warnings],
        }


def _check_device(step: WorkflowStep, report: ValidationReport) -> None:
    """Whether a distributed step can actually run where it says (phase 14).

    An unknown or untrusted device is an **error**: the workflow would fail at
    that step every time, and finding that out on a schedule at 3am is the
    failure this whole module exists to prevent. A device that is merely
    *offline* is a **warning** — machines get turned off, and the run parks as
    WAITING_FOR_DEVICE rather than failing, which is a legitimate outcome.
    """
    try:
        from distributed.identity import local
        from distributed.registry import registry as device_registry
    except Exception:  # noqa: BLE001 - distribution unavailable is checked at run time
        return

    if step.target_device == local.device_id:
        return

    device = device_registry.get(step.target_device)
    if device is None:
        report.issues.append(
            Issue(
                "unknown_device",
                f"step '{step.step_id}' targets device '{step.target_device}', "
                "which is not registered",
                step_id=step.step_id,
            )
        )
        return

    if not device.trust_state.may_execute:
        report.issues.append(
            Issue(
                "untrusted_device",
                f"step '{step.step_id}' targets '{device.name}', which is "
                f"{device.trust_state.value} and may not execute anything",
                step_id=step.step_id,
            )
        )
        return

    from automation.registry import registry as tool_registry

    if step.kind is StepKind.ACTION and tool_registry.has(step.action):
        if not tool_registry.get(step.action).scope.remotable:
            report.issues.append(
                Issue(
                    "local_only_tool",
                    f"step '{step.step_id}' sends '{step.action}' to another device, but "
                    "that tool addresses this machine's own screen or input state",
                    step_id=step.step_id,
                )
            )
            return

    if not device.status.can_receive_tasks:
        report.issues.append(
            Issue(
                "device_offline",
                f"step '{step.step_id}' targets '{device.name}', which is "
                f"{device.status.value}; the run will wait for it",
                severity="warning",
                step_id=step.step_id,
            )
        )


def _check_tool(step: WorkflowStep, report: ValidationReport) -> None:
    """An ACTION step must name a tool that exists, with usable parameters.

    Parameters are checked with the tool's own schema — the same code that will
    reject them at execution time, rather than a parallel guess at it.
    """
    from automation.registry import ToolError, registry

    if not step.action:
        report.issues.append(
            Issue("missing_action", f"step '{step.step_id}' names no action", step_id=step.step_id)
        )
        return

    if not registry.has(step.action):
        report.issues.append(
            Issue(
                "unknown_tool",
                f"step '{step.step_id}' calls '{step.action}', which is not a registered tool",
                step_id=step.step_id,
            )
        )
        return

    try:
        registry.get(step.action).parse(step.parameters)
    except ToolError as exc:
        report.issues.append(
            Issue("bad_parameters", f"step '{step.step_id}': {exc.message}", step_id=step.step_id)
        )
    except Exception as exc:  # noqa: BLE001 - a custom validator may raise anything
        report.issues.append(
            Issue(
                "bad_parameters",
                f"step '{step.step_id}': parameters rejected by {step.action} ({exc})",
                step_id=step.step_id,
            )
        )


def _check_skill(step: WorkflowStep, report: ValidationReport) -> None:
    """A SKILL step must name an installed, enabled skill (phase 13, step 14).

    Being disabled is an *error*, not a warning: the spec requires that a
    disabled skill cannot execute or be triggered by a workflow, and a workflow
    that would fail at 9am on a Tuesday should be refused at edit time instead.
    """
    from skills.models import SkillStatus
    from skills.registry import registry as skill_registry

    if not step.action:
        report.issues.append(
            Issue("missing_skill", f"skill step '{step.step_id}' names no skill",
                  step_id=step.step_id)
        )
        return

    record = skill_registry.get(step.action)
    if record is None:
        report.issues.append(
            Issue(
                "unknown_skill",
                f"step '{step.step_id}' calls skill '{step.action}', which is not installed",
                step_id=step.step_id,
            )
        )
        return

    if record.status is not SkillStatus.ENABLED:
        report.issues.append(
            Issue(
                "skill_disabled",
                f"step '{step.step_id}' calls '{step.action}', which is "
                f"{record.status.value}, not enabled",
                step_id=step.step_id,
            )
        )

    if record.ungranted_permissions:
        report.issues.append(
            Issue(
                "skill_needs_permission",
                f"'{step.action}' has not been granted "
                + ", ".join(p.value for p in record.ungranted_permissions),
                step_id=step.step_id,
            )
        )


def _detect_cycle(steps: list[WorkflowStep]) -> list[str]:
    """Return a cycle in `depends_on`, or an empty list.

    Iterative depth-first search: a deeply chained workflow should not be able
    to blow the Python stack while we are checking it for hazards.
    """
    graph = {s.step_id: list(s.depends_on) for s in steps}
    WHITE, GREY, BLACK = 0, 1, 2
    colour = {node: WHITE for node in graph}

    for start in graph:
        if colour[start] != WHITE:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        path: list[str] = []
        colour[start] = GREY
        path.append(start)

        while stack:
            node, index = stack.pop()
            neighbours = graph.get(node, [])
            if index < len(neighbours):
                stack.append((node, index + 1))
                nxt = neighbours[index]
                if nxt not in graph:
                    continue  # missing dependency; reported separately
                if colour[nxt] == GREY:
                    return path[path.index(nxt):] + [nxt]
                if colour[nxt] == WHITE:
                    colour[nxt] = GREY
                    path.append(nxt)
                    stack.append((nxt, 0))
            else:
                colour[node] = BLACK
                if path and path[-1] == node:
                    path.pop()
    return []


def validate(workflow: Workflow) -> ValidationReport:
    """Check a workflow definition before it may be enabled."""
    report = ValidationReport()

    if not workflow.name.strip():
        report.issues.append(Issue("no_name", "the workflow has no name"))

    if not workflow.steps:
        report.issues.append(Issue("no_steps", "the workflow has no steps"))
        return report

    if len(workflow.steps) > workflow.limits.max_steps:
        report.issues.append(
            Issue(
                "too_many_steps",
                f"{len(workflow.steps)} steps exceeds the limit of {workflow.limits.max_steps}",
            )
        )

    # Limits may be lowered, never raised past the hard ceilings.
    limits = workflow.limits
    for name, value, ceiling in (
        ("max_runtime_seconds", limits.max_runtime_seconds, MAX_RUNTIME_SECONDS),
        ("max_steps", limits.max_steps, MAX_STEPS),
        ("max_retries", limits.max_retries, MAX_RETRIES_PER_STEP),
        ("max_parallel", limits.max_parallel, MAX_PARALLEL),
    ):
        if value > ceiling:
            report.issues.append(
                Issue("limit_too_high", f"{name}={value} exceeds the hard ceiling of {ceiling}")
            )

    seen_ids: set[str] = set()
    approval_seen = False

    for step in workflow.steps:
        if step.step_id in seen_ids:
            report.issues.append(
                Issue("duplicate_step_id", f"step id '{step.step_id}' appears twice",
                      step_id=step.step_id)
            )
        seen_ids.add(step.step_id)

        if step.kind is StepKind.ACTION:
            _check_tool(step, report)
        elif step.kind is StepKind.SKILL:
            _check_skill(step, report)
        elif step.kind is StepKind.APPROVAL:
            approval_seen = True
            if not step.approval_prompt.strip():
                report.issues.append(
                    Issue("no_prompt", f"approval step '{step.step_id}' asks the user nothing",
                          step_id=step.step_id)
                )
        elif step.kind is StepKind.LOOP:
            if step.max_iterations <= 0 or step.max_iterations > MAX_LOOP_ITERATIONS:
                report.issues.append(
                    Issue(
                        "unbounded_loop",
                        f"loop '{step.step_id}' allows {step.max_iterations} iterations; "
                        f"the limit is 1..{MAX_LOOP_ITERATIONS}",
                        step_id=step.step_id,
                    )
                )
            if not step.loop_over.strip():
                report.issues.append(
                    Issue("loop_without_source", f"loop '{step.step_id}' has nothing to iterate",
                          step_id=step.step_id)
                )

        if step.target_device:
            _check_device(step, report)

        if step.timeout <= 0:
            report.issues.append(
                Issue("bad_timeout", f"step '{step.step_id}' has a non-positive timeout",
                      step_id=step.step_id)
            )

        if step.retry.max_attempts > limits.max_retries:
            report.issues.append(
                Issue(
                    "too_many_retries",
                    f"step '{step.step_id}' allows {step.retry.max_attempts} attempts, "
                    f"over the workflow limit of {limits.max_retries}",
                    step_id=step.step_id,
                )
            )

        # A step that can change something must say how it will be checked.
        if step.risk.numeric >= VERIFY_RISK_FLOOR.numeric and step.verification.method == "none":
            report.issues.append(
                Issue(
                    "unverified_risk",
                    f"step '{step.step_id}' is {step.risk.value} risk and declares no verification",
                    step_id=step.step_id,
                )
            )

        # An external side effect needs a human gate somewhere before it.
        if any(p in APPROVAL_REQUIRED for p in step.permissions) and not approval_seen:
            report.issues.append(
                Issue(
                    "unapproved_side_effect",
                    f"step '{step.step_id}' has an external side effect with no preceding "
                    "approval step",
                    step_id=step.step_id,
                )
            )

        for condition in step.preconditions:
            if condition.check in {
                ConditionCheck.PREVIOUS_STEP_SUCCEEDED,
                ConditionCheck.PREVIOUS_STEP_FAILED,
            } and condition.subject and condition.subject not in {s.step_id for s in workflow.steps}:
                report.issues.append(
                    Issue(
                        "unknown_condition_subject",
                        f"step '{step.step_id}' waits on step '{condition.subject}', "
                        "which does not exist",
                        step_id=step.step_id,
                    )
                )

        if not step.description.strip():
            report.issues.append(
                Issue("no_description", f"step '{step.step_id}' has no description",
                      severity="warning", step_id=step.step_id)
            )

    # Dependencies must resolve, and the graph must be acyclic.
    for step in workflow.steps:
        for dependency in step.depends_on:
            if dependency not in seen_ids:
                report.issues.append(
                    Issue(
                        "unknown_dependency",
                        f"step '{step.step_id}' depends on '{dependency}', which does not exist",
                        step_id=step.step_id,
                    )
                )
            if dependency == step.step_id:
                report.issues.append(
                    Issue("self_dependency", f"step '{step.step_id}' depends on itself",
                          step_id=step.step_id)
                )

    cycle = _detect_cycle(workflow.steps)
    if cycle:
        report.issues.append(
            Issue("dependency_cycle", "steps depend on each other in a cycle: " + " -> ".join(cycle))
        )

    return report


def execution_order(workflow: Workflow) -> list[list[str]]:
    """Group steps into waves that may run together (step 22).

    Each wave contains steps whose dependencies are all satisfied by earlier
    waves. Membership of a wave means "no declared dependency between these" —
    it does **not** by itself mean they are safe to run concurrently. The engine
    still applies the desktop-interference rules before parallelising, because
    two steps with no dependency edge can still both want the foreground window.

    Returns [] when the graph cannot be ordered, which `validate` reports as a
    cycle.
    """
    remaining = {s.step_id: set(s.depends_on) & {x.step_id for x in workflow.steps}
                 for s in workflow.steps}
    order: list[list[str]] = []

    while remaining:
        wave = sorted([sid for sid, deps in remaining.items() if not deps])
        if not wave:
            return []  # cycle
        order.append(wave)
        for sid in wave:
            remaining.pop(sid, None)
        for deps in remaining.values():
            deps.difference_update(wave)

    return order
