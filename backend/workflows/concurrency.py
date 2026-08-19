"""Conflict detection between workflow runs (phase 12, step 40).

Two workflows that each look safe can be unsafe together. The spec's example is
the sharp one: workflow A edits project files while workflow B deletes them.
Neither definition is wrong; running them at the same moment is.

The rule this module encodes is that conflicts are decided from *declared*
resources, not from what a run turns out to touch. A step names a tool and typed
parameters, so the paths and applications it will reach are knowable before it
runs — which is the only useful time to know them.

Three resource classes, each with a different sharing rule:

``DESKTOP``     exclusive. There is one foreground window and one cursor, so two
                runs driving the desktop are not slow, they are wrong: the
                keystrokes interleave into whichever window happened to be
                focused.
``FILE``        exclusive per overlapping path prefix, and only when at least
                one side writes. Two readers are fine.
``APPLICATION`` advisory. Two runs using Chrome usually coexist; one closing it
                while the other types into it does not.

The verdict is a recommendation with a reason, not an action. `manager` decides
whether to block, queue or ask — that is a policy choice, and burying it here
would make it unchangeable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from workflows.models import Permission, StepKind, Workflow, WorkflowStep

#: Parameter names that carry a filesystem path, across the registered tools.
_PATH_KEYS = ("path", "source", "destination", "target", "location", "folder", "file")

#: Parameter names that name an application.
_APP_KEYS = ("name", "application", "app", "process")

#: Tools that take exclusive control of the foreground. Derived from the
#: registry's `requires_focus` flag at call time rather than duplicated here.
_DESKTOP_CATEGORIES = frozenset({"input", "applications"})


class ResourceKind(str, Enum):
    DESKTOP = "desktop"
    FILE = "file"
    APPLICATION = "application"
    BROWSER = "browser"


class Disposition(str, Enum):
    """What the manager should do about a detected conflict."""

    ALLOW = "allow"
    QUEUE = "queue"
    BLOCK = "block"
    ASK_USER = "ask_user"


@dataclass(frozen=True)
class Resource:
    kind: ResourceKind
    #: A path, an application name, or "" for the singleton desktop/browser.
    identifier: str = ""
    write: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "identifier": self.identifier, "write": self.write}


@dataclass
class Conflict:
    resource: Resource
    reason: str
    disposition: Disposition

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource": self.resource.to_dict(),
            "reason": self.reason,
            "disposition": self.disposition.value,
        }


@dataclass
class ConflictReport:
    conflicts: list[Conflict] = field(default_factory=list)

    @property
    def clear(self) -> bool:
        return not self.conflicts

    @property
    def disposition(self) -> Disposition:
        """The strictest disposition any conflict asks for."""
        if not self.conflicts:
            return Disposition.ALLOW
        order = [Disposition.ALLOW, Disposition.QUEUE, Disposition.ASK_USER, Disposition.BLOCK]
        return max((c.disposition for c in self.conflicts), key=order.index)

    def summary(self) -> str:
        if self.clear:
            return "no conflicting resources"
        return "; ".join(c.reason for c in self.conflicts[:3])

    def to_dict(self) -> dict[str, Any]:
        return {
            "clear": self.clear,
            "disposition": self.disposition.value,
            "summary": self.summary(),
            "conflicts": [c.to_dict() for c in self.conflicts],
        }


def _normalise(raw: str) -> str:
    """A comparable path. Never resolved against the filesystem.

    `resolve()` would touch the disk and follow links, which is both slow and a
    way for a definition to probe for existence. Comparing normalised text is
    enough to spot an overlap, and over-reporting an overlap is the safe error.
    """
    try:
        return str(Path(str(raw)).expanduser()).replace("\\", "/").rstrip("/").lower()
    except (OSError, ValueError):
        return str(raw).strip().lower()


def _overlaps(left: str, right: str) -> bool:
    """True when either path contains the other, or they are equal."""
    if not left or not right:
        return False
    if left == right:
        return True
    return left.startswith(right + "/") or right.startswith(left + "/")


def step_resources(step: WorkflowStep) -> list[Resource]:
    """Everything one step declares it will touch.

    Reads the tool registry for the write/destructive facts rather than
    pattern-matching tool names, so a tool added later is classified by its own
    declaration instead of by a list here that nobody remembers to update.

    Used both for cross-workflow conflicts and, by the engine, to decide which
    steps of a single workflow may run at the same time — the two questions have
    the same answer, so they share the derivation.
    """
    from automation.registry import registry

    if step.kind is not StepKind.ACTION or not step.action:
        return []

    found: list[Resource] = []

    def add(resource: Resource) -> None:
        if resource not in found:
            found.append(resource)

    spec = registry.get(step.action) if registry.has(step.action) else None
    category = spec.category if spec is not None else ""
    writes = bool(spec is not None and (spec.destructive or int(spec.permission_level) >= 1))

    # Phase 14: every resource is scoped to the machine it lives on. There is
    # one foreground window *per computer*, not one in the world — so two steps
    # driving two different desktops do not conflict, and forgetting this would
    # serialise a distributed workflow down to the speed of one machine.
    device = (step.target_device or "").strip().lower()

    def scoped(identifier: str) -> str:
        return f"{device}::{identifier}" if device else identifier

    if category in _DESKTOP_CATEGORIES or (spec is not None and spec.requires_focus):
        add(Resource(ResourceKind.DESKTOP, scoped(""), write=True))

    if category == "browser":
        add(Resource(ResourceKind.BROWSER, scoped(""), write=writes))

    for key in _PATH_KEYS:
        value = step.parameters.get(key)
        if isinstance(value, str) and value.strip():
            add(Resource(ResourceKind.FILE, scoped(_normalise(value)), write=writes))

    for key in _APP_KEYS:
        value = step.parameters.get(key)
        if isinstance(value, str) and value.strip() and category == "applications":
            add(
                Resource(
                    ResourceKind.APPLICATION,
                    scoped(value.strip().lower().removesuffix(".exe")),
                    # Closing an application is the destructive direction.
                    write=step.action == "close_application",
                )
            )

    return found


def resources_of(workflow: Workflow) -> list[Resource]:
    """Everything a workflow declares it will touch, across all its steps."""
    found: list[Resource] = []
    for step in workflow.steps:
        for resource in step_resources(step):
            if resource not in found:
                found.append(resource)

    # A workflow that declares desktop control gets the desktop resource even if
    # no individual tool did — the permission is the user-facing claim.
    if Permission.DESKTOP_CONTROL in workflow.required_permissions:
        desktop = Resource(ResourceKind.DESKTOP, "", write=True)
        if desktop not in found:
            found.append(desktop)

    return found


def compare(candidate: Workflow, running: Workflow) -> ConflictReport:
    """Whether `candidate` may run while `running` is in flight."""
    report = ConflictReport()
    mine = resources_of(candidate)
    theirs = resources_of(running)

    for resource in mine:
        for other in theirs:
            if resource.kind is not other.kind:
                continue

            if resource.kind is ResourceKind.DESKTOP:
                # One cursor, one foreground window — *per computer*. Two runs
                # driving two different machines are not competing for either.
                if resource.identifier != other.identifier:
                    continue
                # This is not a slowdown, it is interleaved keystrokes landing
                # in the wrong application.
                report.conflicts.append(
                    Conflict(
                        resource=resource,
                        reason=(
                            f"'{running.name}' is already driving the desktop; two runs cannot "
                            "share the keyboard and foreground window"
                        ),
                        disposition=Disposition.QUEUE,
                    )
                )
                break

            if resource.kind is ResourceKind.FILE:
                if not (resource.write or other.write):
                    continue  # two readers are fine
                if _overlaps(resource.identifier, other.identifier):
                    report.conflicts.append(
                        Conflict(
                            resource=resource,
                            reason=(
                                f"'{running.name}' is writing under '{other.identifier}', which "
                                f"overlaps '{resource.identifier}'"
                            ),
                            disposition=Disposition.BLOCK,
                        )
                    )
                    break

            if resource.kind is ResourceKind.APPLICATION:
                if resource.identifier != other.identifier:
                    continue
                if resource.write or other.write:
                    report.conflicts.append(
                        Conflict(
                            resource=resource,
                            reason=(
                                f"'{running.name}' is closing '{other.identifier}' while this run "
                                "expects it to stay open"
                            ),
                            disposition=Disposition.ASK_USER,
                        )
                    )
                    break

            if (
                resource.kind is ResourceKind.BROWSER
                and resource.identifier == other.identifier
                and (resource.write or other.write)
            ):
                report.conflicts.append(
                    Conflict(
                        resource=resource,
                        reason=f"'{running.name}' is already driving the managed browser session",
                        disposition=Disposition.QUEUE,
                    )
                )
                break

    return report


def check(candidate: Workflow, active: list[Workflow]) -> ConflictReport:
    """Compare against every in-flight workflow at once."""
    combined = ConflictReport()
    for running in active:
        if running.workflow_id == candidate.workflow_id:
            # The same definition running twice conflicts with itself by
            # definition — it will retrace the same steps over the same state.
            combined.conflicts.append(
                Conflict(
                    resource=Resource(ResourceKind.DESKTOP),
                    reason=f"'{candidate.name}' is already running",
                    disposition=Disposition.BLOCK,
                )
            )
            continue
        combined.conflicts.extend(compare(candidate, running).conflicts)
    return combined
