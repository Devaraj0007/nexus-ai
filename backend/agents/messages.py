"""The only vocabulary agents share.

Phase 8.4 is explicit that agents must not execute each other's free-form text.
So there is no message type carrying prose to be acted on: an `Assignment` names
a registered tool and its parameters, and an `AgentResult` reports what
happened. Anything an agent wants to *say* travels in `summary`, which nothing
executes.

This is the same discipline the model already works under — it emits a
`PlanStep`, never a command line — extended to agent-to-agent traffic, because
an agent is no more trustworthy as an instruction source than a model is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class AgentStatus(str, Enum):
    OK = "ok"
    FAILED = "failed"
    REFUSED = "refused"  # outside this agent's domain, or forbidden
    TIMEOUT = "timeout"
    SKIPPED = "skipped"  # the world already satisfied it


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class Assignment:
    """One unit of work handed to a specialist."""

    tool: str
    parameters: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    expectation: str = ""
    task_id: str = ""
    #: Set by the orchestrator when it hands work over; informational only.
    requested_by: str = "orchestrator"
    optional: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "parameters": self.parameters,
            "description": self.description,
            "expectation": self.expectation,
            "task_id": self.task_id,
            "requested_by": self.requested_by,
            "optional": self.optional,
        }

    @classmethod
    def from_step(cls, step: dict[str, Any], *, task_id: str = "") -> "Assignment":
        return cls(
            tool=str(step.get("tool", "")),
            parameters=step.get("parameters") or {},
            description=str(step.get("description", "")),
            expectation=str(step.get("expectation", "")),
            task_id=task_id,
            optional=bool(step.get("optional")),
        )


@dataclass
class AgentResult:
    """What a specialist reports back. Never an instruction."""

    agent: str
    status: AgentStatus = AgentStatus.OK
    #: Human-readable outcome. Displayed and logged; never executed.
    summary: str = ""
    error: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    evidence: str | None = None
    duration_ms: int = 0
    attempts: int = 0
    #: Agents tried before this one succeeded or gave up.
    handovers: list[str] = field(default_factory=list)
    at: str = field(default_factory=_now)

    @property
    def success(self) -> bool:
        return self.status in {AgentStatus.OK, AgentStatus.SKIPPED}

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "status": self.status.value,
            "success": self.success,
            "summary": self.summary,
            "error": self.error,
            "data": self.data,
            "evidence": self.evidence,
            "duration_ms": self.duration_ms,
            "attempts": self.attempts,
            "handovers": self.handovers,
            "at": self.at,
        }
