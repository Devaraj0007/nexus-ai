"""Context-aware automation (phase 18, step 18.8).

    "Start my usual development environment."

An environment is a named list of things the operator wants open: applications,
optionally a project whose root and applications come with it. It is declared,
never inferred — Nexus does not decide what your usual setup is by watching you,
it asks you to say so once and then does exactly that.

Execution goes through the kernel, one step at a time, and that is the whole
point of the module being this small. There is no environment engine, no
special execution path and no bypass: each application is opened by the
`open_application` capability through `kernel.execute`, which means every one
of them passes the same capability resolution, the same policy gate, the same
permission prompt and the same verification as if the operator had typed it.

A partial start is reported as partial. If three of four applications open, the
result says which one did not and why, rather than reporting success because
the loop finished.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from knowledge.models import (
    MemoryRecord,
    MemoryScope,
    MemorySource,
    MemoryType,
    Permission,
    Retention,
)
from knowledge.store import store

log = logging.getLogger("nexus.knowledge.environments")

#: Applications one environment may name. A ceiling, so "start everything"
#: cannot become forty launches from one sentence.
MAX_APPLICATIONS = 8

_ENVIRONMENT_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,32}$")


@dataclass
class Environment:
    """A named set of applications the operator wants started together."""

    environment_id: str
    name: str = ""
    applications: list[str] = field(default_factory=list)
    project_id: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "environment_id": self.environment_id,
            "name": self.name or self.environment_id,
            "applications": self.applications,
            "project_id": self.project_id,
            "note": self.note[:300],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Environment":
        return cls(
            environment_id=str(payload.get("environment_id", "")),
            name=str(payload.get("name", "")),
            applications=[str(a) for a in (payload.get("applications") or [])][
                :MAX_APPLICATIONS
            ],
            project_id=str(payload.get("project_id", "")),
            note=str(payload.get("note", ""))[:300],
        )


def define(environment: Environment) -> MemoryRecord:
    """Record an environment the operator described."""
    if not _ENVIRONMENT_ID.match(environment.environment_id or ""):
        raise ValueError(
            "an environment id must be lowercase letters, digits, '-' or '_'"
        )
    if not environment.applications and not environment.project_id:
        raise ValueError("an environment must name at least one application or a project")
    if len(environment.applications) > MAX_APPLICATIONS:
        raise ValueError(f"an environment may name at most {MAX_APPLICATIONS} applications")

    return store.put(
        MemoryRecord(
            key=f"environment:{environment.environment_id}",
            value=environment.to_dict(),
            type=MemoryType.WORKFLOW,
            source=MemorySource.USER,
            scope=MemoryScope.GLOBAL,
            retention=Retention.PERMANENT,
            permission=Permission.LOCAL_ONLY,
            note=environment.note,
        )
    )


def all_environments() -> list[Environment]:
    return [
        Environment.from_dict(record.value)
        for record in store.usable(type=MemoryType.WORKFLOW)
        if record.key.startswith("environment:") and isinstance(record.value, dict)
    ]


def get(environment_id: str) -> Environment | None:
    return next(
        (e for e in all_environments() if e.environment_id == environment_id), None
    )


def delete(environment_id: str) -> bool:
    record = MemoryRecord(
        key=f"environment:{environment_id}",
        value=None,
        type=MemoryType.WORKFLOW,
        scope=MemoryScope.GLOBAL,
    )
    return store.delete(record.record_id)


def resolve(environment_id: str) -> tuple[Environment | None, list[str], str]:
    """(environment, applications to open, why not).

    A project's own applications are folded in, de-duplicated, in the order the
    environment then the project named them.
    """
    environment = get(environment_id)
    if environment is None:
        return None, [], f"no environment named '{environment_id}' has been defined"

    applications = list(environment.applications)
    if environment.project_id:
        from knowledge.personal import personal

        project = personal.project(environment.project_id)
        if project is None:
            return (
                environment,
                applications,
                f"the environment names project '{environment.project_id}', which no "
                "longer exists; opening only its applications",
            )
        for application in project.applications:
            if application not in applications:
                applications.append(application)

    if not applications:
        return environment, [], "this environment names nothing to open"
    return environment, applications[:MAX_APPLICATIONS], ""


async def start(environment_id: str, *, source: str = "text") -> dict[str, Any]:
    """Open an environment's applications through the kernel, one at a time.

    Every launch is a normal kernel execution: resolved, gated, permitted,
    executed and verified. Nothing here touches the operating system.
    """
    environment, applications, problem = resolve(environment_id)
    if environment is None:
        return {"started": False, "reason": problem, "environment": environment_id}
    if not applications:
        return {
            "started": False,
            "reason": problem or "this environment names nothing to open",
            "environment": environment.to_dict(),
        }

    from kernel.core import kernel
    from kernel.models import ExecutionKind, ExecutionStatus, VerificationState

    results: list[dict[str, Any]] = []
    for application in applications:
        try:
            result = await kernel.execute(
                f"open {application}",
                kind=ExecutionKind.TOOL,
                tool="open_application",
                parameters={"name": application},
                source=source,
            )
            results.append(
                {
                    "application": application,
                    "execution_id": result.execution_id,
                    "status": result.status.value,
                    "verification": result.verification.value,
                    # Strict on purpose. Each execution here opens exactly one
                    # application, so PARTIAL_SUCCESS means that application
                    # did not open -- and a verification of FAIL means it
                    # demonstrably did not, whatever the status says.
                    "succeeded": (
                        result.status is ExecutionStatus.SUCCESS
                        and result.verification is not VerificationState.FAIL
                    ),
                    "error": "; ".join(result.errors)[:200],
                }
            )
        except Exception as exc:  # noqa: BLE001 - one failure is not the whole start
            results.append(
                {
                    "application": application,
                    "succeeded": False,
                    "status": "FAILED",
                    "error": f"{type(exc).__name__}: {exc}"[:200],
                }
            )

    opened = [r for r in results if r.get("succeeded")]
    failed = [r for r in results if not r.get("succeeded")]
    return {
        # Partial is partial. The loop finishing is not success.
        "started": bool(opened) and not failed,
        "partial": bool(opened) and bool(failed),
        "environment": environment.to_dict(),
        "requested": applications,
        "opened": [r["application"] for r in opened],
        "failed": [
            {"application": r["application"], "error": r.get("error", "")} for r in failed
        ],
        "results": results,
        "note": problem,
    }
