"""Task state.

`AgentState` is the LangGraph channel dict. `TaskRecord` is the richer object
the API and the UI see; the two are kept in sync by the runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, TypedDict


class TaskStatus(str, Enum):
    PENDING = "pending"
    #: Accepted and waiting for the desktop to be free (phase 7 task queue).
    QUEUED = "queued"
    PLANNING = "planning"
    WAITING_FOR_PERMISSION = "waiting_for_permission"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    RECOVERING = "recovering"
    AWAITING_USER = "awaiting_user"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}


class AgentState(TypedDict, total=False):
    """Channels carried through the LangGraph run."""

    task_id: str
    request: str
    sanitised_request: str
    injection_findings: list[str]

    intent: dict[str, Any]
    plan: list[dict[str, Any]]
    plan_meta: dict[str, Any]

    #: Complexity tier and the reasoning budget it bought (phase 7).
    budget: dict[str, Any]
    #: Structural validation report, separate from the security decision.
    validation: dict[str, Any]
    #: Derived goal/sub-goal progress, projected from the plan and the steps done.
    goal_state: dict[str, Any]
    #: Post-task self-critique. Advisory: nothing consumes it as an instruction.
    evaluation: dict[str, Any]

    step_index: int
    current_step: dict[str, Any]
    last_result: dict[str, Any]
    last_observation: dict[str, Any]
    last_verification: dict[str, Any]

    completed_steps: list[dict[str, Any]]
    failed_steps: list[dict[str, Any]]

    status: str
    error: str
    question: str
    recovery_attempts: int
    iterations: int

    #: Untrusted text gathered from pages/files, for the final summary.
    external_content: list[str]
    final: dict[str, Any]
    cancelled: bool

    #: Why the last step failed, in a form the recovery node can act on.
    _outcome_flags: dict[str, bool]


@dataclass
class StepRecord:
    index: int
    tool: str
    parameters: dict[str, Any]
    description: str = ""
    expectation: str = ""
    success: bool = False
    message: str = ""
    error: str = ""
    evidence: str | None = None
    duration_ms: int = 0
    risk_level: int = 0
    verification: dict[str, Any] = field(default_factory=dict)
    started_at: str = ""
    finished_at: str = ""
    #: Structured result payload, kept so a later turn can resolve a reference
    #: ("the first result") against what this step actually produced. Contains
    #: web-derived text, so every consumer must treat it as untrusted data.
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "tool": self.tool,
            "parameters": self.parameters,
            "description": self.description,
            "expectation": self.expectation,
            "success": self.success,
            "message": self.message,
            "error": self.error,
            "evidence": self.evidence,
            "duration_ms": self.duration_ms,
            "risk_level": self.risk_level,
            "verification": self.verification,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "data": self.data,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class TaskRecord:
    task_id: str
    request: str
    source: str = "text"  # text | voice | api
    status: TaskStatus = TaskStatus.PENDING
    intent: dict[str, Any] = field(default_factory=dict)
    plan: list[dict[str, Any]] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    error: str = ""
    question: str = ""
    final: dict[str, Any] = field(default_factory=dict)
    #: Phase 7 reasoning artefacts: how hard the request was rated, whether the
    #: plan was structurally sound, how far the goal got, and the self-critique.
    budget: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)
    goal_state: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    finished_at: str = ""
    risk_level: int = 0
    recovery_attempts: int = 0

    def touch(self) -> None:
        self.updated_at = _now()

    def to_dict(self, *, include_steps: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "task_id": self.task_id,
            "request": self.request,
            "source": self.source,
            "status": self.status.value,
            "intent": self.intent,
            "plan": self.plan,
            "error": self.error,
            "question": self.question,
            "final": self.final,
            "budget": self.budget,
            "validation": self.validation,
            "goal_state": self.goal_state,
            "evaluation": self.evaluation,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
            "risk_level": self.risk_level,
            "recovery_attempts": self.recovery_attempts,
            "step_count": len(self.steps),
            "completed_count": sum(1 for s in self.steps if s.success),
        }
        if include_steps:
            data["steps"] = [s.to_dict() for s in self.steps]
        return data
