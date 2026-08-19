"""Kernel data model: state machine, execution context, plan, result.

Three things live here and nothing else: the states an execution may be in and
the transitions between them, the context that carries one execution through
the pipeline, and the shapes the kernel returns.

The state machine is the point. Every stage of the pipeline is a state, every
move between them is recorded, and the transition table is written so that
`EXECUTING` is unreachable except through `POLICY_CHECK`. That is not a
convention a caller can politely observe -- `transition()` raises on anything
absent from the table, so a code path that tries to skip the gate fails loudly
rather than running.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from security.risk_classifier import RiskLevel


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# ---------------------------------------------------------------------------
# States (section 3)
# ---------------------------------------------------------------------------


class KernelState(str, Enum):
    CREATED = "CREATED"
    INTENT_ANALYSIS = "INTENT_ANALYSIS"
    CONTEXT_BUILDING = "CONTEXT_BUILDING"
    PLANNING = "PLANNING"
    CAPABILITY_RESOLUTION = "CAPABILITY_RESOLUTION"
    POLICY_CHECK = "POLICY_CHECK"
    WAITING_FOR_PERMISSION = "WAITING_FOR_PERMISSION"
    READY = "READY"
    EXECUTING = "EXECUTING"
    OBSERVING = "OBSERVING"
    VERIFYING = "VERIFYING"
    RECOVERING = "RECOVERING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

    @property
    def terminal(self) -> bool:
        return self in {KernelState.COMPLETED, KernelState.FAILED, KernelState.CANCELLED}


#: Every non-terminal state may be cancelled, so CANCELLED is added to each row
#: below rather than written out twelve times.
_TRANSITIONS: dict[KernelState, set[KernelState]] = {
    KernelState.CREATED: {
        KernelState.CONTEXT_BUILDING, KernelState.INTENT_ANALYSIS, KernelState.FAILED,
    },
    KernelState.CONTEXT_BUILDING: {
        KernelState.INTENT_ANALYSIS, KernelState.PLANNING, KernelState.FAILED,
    },
    KernelState.INTENT_ANALYSIS: {
        KernelState.CONTEXT_BUILDING, KernelState.PLANNING, KernelState.FAILED,
    },
    KernelState.PLANNING: {KernelState.CAPABILITY_RESOLUTION, KernelState.FAILED},
    # No edge to EXECUTING. Capability resolution answers "does this exist and
    # is it reachable"; it does not answer "may it run", and the only way on is
    # through the policy gate.
    KernelState.CAPABILITY_RESOLUTION: {KernelState.POLICY_CHECK, KernelState.FAILED},
    KernelState.POLICY_CHECK: {
        KernelState.WAITING_FOR_PERMISSION, KernelState.READY, KernelState.FAILED,
    },
    KernelState.WAITING_FOR_PERMISSION: {KernelState.READY, KernelState.FAILED},
    # READY -> POLICY_CHECK is deliberate, not a loosening: the execution loop
    # re-gates every step it is about to run, including the first, so that a
    # step spliced in by recovery goes through the same door as a planned one.
    KernelState.READY: {
        KernelState.POLICY_CHECK, KernelState.EXECUTING,
        KernelState.FAILED, KernelState.COMPLETED,
    },
    KernelState.EXECUTING: {
        KernelState.OBSERVING, KernelState.VERIFYING, KernelState.RECOVERING,
        KernelState.COMPLETED, KernelState.FAILED,
    },
    KernelState.OBSERVING: {
        KernelState.VERIFYING, KernelState.RECOVERING,
        KernelState.COMPLETED, KernelState.FAILED,
    },
    # Back to POLICY_CHECK, never straight to EXECUTING: the next step of a
    # multi-step plan is a new action and is gated as one.
    KernelState.VERIFYING: {
        KernelState.POLICY_CHECK, KernelState.RECOVERING,
        KernelState.COMPLETED, KernelState.FAILED,
    },
    KernelState.RECOVERING: {
        KernelState.POLICY_CHECK, KernelState.COMPLETED, KernelState.FAILED,
    },
    KernelState.COMPLETED: set(),
    KernelState.FAILED: set(),
    KernelState.CANCELLED: set(),
}

for _state, _targets in _TRANSITIONS.items():
    if not _state.terminal:
        _targets.add(KernelState.CANCELLED)


class InvalidTransition(Exception):
    """Raised when a caller tries to move an execution somewhere it cannot go."""

    def __init__(self, current: KernelState, target: KernelState) -> None:
        super().__init__(f"{current.value} -> {target.value} is not a permitted transition")
        self.current = current
        self.target = target


def may_transition(current: KernelState, target: KernelState) -> bool:
    return target in _TRANSITIONS.get(current, set())


# ---------------------------------------------------------------------------
# Enumerations used across the pipeline
# ---------------------------------------------------------------------------


class ExecutionKind(str, Enum):
    """What the caller asked for. Decides which provider path is taken."""

    DIRECT = "direct"        # natural-language request; the kernel plans it
    TOOL = "tool"            # one named registered tool
    SKILL = "skill"
    WORKFLOW = "workflow"
    REMOTE = "remote"        # one named tool, on a named trusted device
    DESKTOP = "desktop"      # desktop automation


class Provider(str, Enum):
    """Who actually performs an action (section 8)."""

    LOCAL_TOOL = "local_tool"
    REMOTE_TOOL = "remote_tool"
    SKILL = "skill"
    WORKFLOW = "workflow"
    DESKTOP_ACTION = "desktop_action"


class ExecutionStatus(str, Enum):
    """Final states of a kernel execution (section 19)."""

    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    BLOCKED = "BLOCKED"


class ActionStatus(str, Enum):
    """Result of one action inside an execution."""

    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    SKIPPED = "SKIPPED"


class VerificationState(str, Enum):
    """Section 9. UNKNOWN and TIMEOUT are distinct on purpose: "we did not find
    out" and "we ran out of time finding out" call for different responses, and
    collapsing them would hide the second one."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    TIMEOUT = "TIMEOUT"


class KernelError(str, Enum):
    CAPABILITY_UNAVAILABLE = "CAPABILITY_UNAVAILABLE"
    POLICY_BLOCKED = "POLICY_BLOCKED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    DEVICE_UNTRUSTED = "DEVICE_UNTRUSTED"
    DEVICE_UNREACHABLE = "DEVICE_UNREACHABLE"
    PLANNING_FAILED = "PLANNING_FAILED"
    INTENT_REFUSED = "INTENT_REFUSED"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    RUNTIME_EXCEEDED = "RUNTIME_EXCEEDED"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    CANCELLED = "CANCELLED"
    PAUSE_UNSUPPORTED = "PAUSE_UNSUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"


# ---------------------------------------------------------------------------
# Limits (section 13)
# ---------------------------------------------------------------------------


@dataclass
class KernelLimits:
    max_runtime_seconds: float = 300.0
    max_steps: int = 25
    max_retries: int = 3
    max_tool_calls: int = 60
    max_parallel: int = 4

    def clamped(self) -> "KernelLimits":
        """Ceilings a caller cannot raise. A limit a request can set to
        infinity is not a limit."""
        return KernelLimits(
            max_runtime_seconds=max(1.0, min(float(self.max_runtime_seconds), 1800.0)),
            max_steps=max(1, min(int(self.max_steps), 100)),
            max_retries=max(0, min(int(self.max_retries), 5)),
            max_tool_calls=max(1, min(int(self.max_tool_calls), 200)),
            max_parallel=max(1, min(int(self.max_parallel), 8)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_runtime_seconds": self.max_runtime_seconds,
            "max_steps": self.max_steps,
            "max_retries": self.max_retries,
            "max_tool_calls": self.max_tool_calls,
            "max_parallel": self.max_parallel,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "KernelLimits":
        data = data or {}
        base = cls()
        return cls(
            max_runtime_seconds=float(data.get("max_runtime_seconds", base.max_runtime_seconds)),
            max_steps=int(data.get("max_steps", base.max_steps)),
            max_retries=int(data.get("max_retries", base.max_retries)),
            max_tool_calls=int(data.get("max_tool_calls", base.max_tool_calls)),
            max_parallel=int(data.get("max_parallel", base.max_parallel)),
        ).clamped()


# ---------------------------------------------------------------------------
# Plan (section 5)
# ---------------------------------------------------------------------------


@dataclass
class KernelPlanStep:
    """One step of a structured plan.

    `capability` names something registered. No field on this object carries
    code, a command or an expression, which is what makes "AI cannot create
    arbitrary executable operations" a property of the type rather than a rule
    somebody has to remember.
    """

    id: str
    capability: str
    parameters: dict[str, Any] = field(default_factory=dict)
    target: str = ""              # application, device id, url -- descriptive
    description: str = ""
    risk: RiskLevel = RiskLevel.SAFE
    verification: str = ""        # the verification capability to apply
    optional: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "capability": self.capability,
            "parameters": self.parameters,
            "target": self.target,
            "description": self.description,
            "risk": self.risk.name,
            "risk_level": int(self.risk),
            "verification": self.verification,
            "optional": self.optional,
        }


@dataclass
class KernelPlan:
    goal: str = ""
    steps: list[KernelPlanStep] = field(default_factory=list)
    source: str = "ai"            # fastpath | ai | explicit
    expected_outcome: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "source": self.source,
            "expected_outcome": self.expected_outcome,
            "step_count": len(self.steps),
        }


# ---------------------------------------------------------------------------
# Capability resolution (section 6)
# ---------------------------------------------------------------------------


@dataclass
class CapabilityResolution:
    capability: str
    provider: Provider | None = None
    target: str = ""              # device id; empty means this computer
    available: bool = False
    permissions: list[str] = field(default_factory=list)
    risk: RiskLevel = RiskLevel.SAFE
    verification: str = ""
    reason: str = ""
    error_code: KernelError | None = None
    #: Application-profile hints, when the step names an application (29.3).
    profile: dict[str, Any] = field(default_factory=dict)
    #: The concrete thing to invoke: a tool name, a skill id, a workflow id.
    handle: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "provider": self.provider.value if self.provider else None,
            "target": self.target or "local",
            "available": self.available,
            "permissions": self.permissions,
            "risk": int(self.risk),
            "risk_label": self.risk.label,
            "verification": self.verification,
            "reason": self.reason,
            "error_code": self.error_code.value if self.error_code else None,
            "profile": self.profile,
            "handle": self.handle,
        }


# ---------------------------------------------------------------------------
# Unified execution result (section 8)
# ---------------------------------------------------------------------------


@dataclass
class Artifact:
    kind: str                     # screenshot | file | output | remote
    reference: str
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "reference": self.reference, "description": self.description}


@dataclass
class ActionResult:
    """What every provider returns, whatever it actually did."""

    status: ActionStatus = ActionStatus.FAILED
    output: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    artifacts: list[Artifact] = field(default_factory=list)
    error: str | None = None
    error_code: KernelError | None = None
    provider: Provider | None = None
    capability: str = ""
    step_id: str = ""
    duration_ms: int = 0
    observation: dict[str, Any] = field(default_factory=dict)
    started_at: str = field(default_factory=_now)
    finished_at: str = ""
    #: Set when the security layer refused. Recovery must not route around it.
    policy_blocked: bool = False
    permission_denied: bool = False

    @property
    def ok(self) -> bool:
        return self.status is ActionStatus.SUCCESS

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "output": self.output,
            "verification": self.verification,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "error": self.error,
            "error_code": self.error_code.value if self.error_code else None,
            "provider": self.provider.value if self.provider else None,
            "capability": self.capability,
            "step_id": self.step_id,
            "duration_ms": self.duration_ms,
            "policy_blocked": self.policy_blocked,
            "permission_denied": self.permission_denied,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


@dataclass
class ProviderHandles:
    """Ids of work the kernel handed to another subsystem.

    Cancellation has to reach the remote task or the workflow run that a step
    actually started, and only the provider knows what id it created. It
    records them here as it goes, so `cancel()` propagates to real work rather
    than to whatever the kernel guessed was running.
    """

    remote_task_ids: list[str] = field(default_factory=list)
    workflow_execution_ids: list[str] = field(default_factory=list)
    skill_execution_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "remote_task_ids": list(self.remote_task_ids),
            "workflow_execution_ids": list(self.workflow_execution_ids),
            "skill_execution_ids": list(self.skill_execution_ids),
        }


# ---------------------------------------------------------------------------
# Timeline and timings (sections 21, 24)
# ---------------------------------------------------------------------------


@dataclass
class TimelineEntry:
    stage: str
    state: str
    at: str = field(default_factory=_now)
    message: str = ""
    ok: bool = True
    detail: dict[str, Any] = field(default_factory=dict)
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "state": self.state,
            "at": self.at,
            "message": self.message,
            "ok": self.ok,
            "detail": self.detail,
            "duration_ms": self.duration_ms,
        }


@dataclass
class KernelTimings:
    """Per-stage latency (section 21). A stage that did not run stays zero and
    is reported as absent rather than as fast."""

    context_ms: int = 0
    intent_ms: int = 0
    planning_ms: int = 0
    capability_ms: int = 0
    policy_ms: int = 0
    permission_ms: int = 0
    execution_ms: int = 0
    observation_ms: int = 0
    verification_ms: int = 0
    recovery_ms: int = 0
    total_ms: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "context_ms": self.context_ms,
            "intent_ms": self.intent_ms,
            "planning_ms": self.planning_ms,
            "capability_ms": self.capability_ms,
            "policy_ms": self.policy_ms,
            "permission_ms": self.permission_ms,
            "execution_ms": self.execution_ms,
            "observation_ms": self.observation_ms,
            "verification_ms": self.verification_ms,
            "recovery_ms": self.recovery_ms,
            "total_ms": self.total_ms,
        }


# ---------------------------------------------------------------------------
# Step record and final result (section 19)
# ---------------------------------------------------------------------------


@dataclass
class StepRecord:
    """One executed step, as history sees it."""

    id: str
    capability: str
    description: str = ""
    provider: str = ""
    target: str = "local"
    status: str = ActionStatus.SKIPPED.value
    risk: int = 0
    verification: str = VerificationState.UNKNOWN.value
    verification_detail: str = ""
    error: str = ""
    duration_ms: int = 0
    attempts: int = 1
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "capability": self.capability,
            "description": self.description,
            "provider": self.provider,
            "target": self.target,
            "status": self.status,
            "risk": self.risk,
            "verification": self.verification,
            "verification_detail": self.verification_detail,
            "error": self.error,
            "duration_ms": self.duration_ms,
            "attempts": self.attempts,
            "artifacts": self.artifacts,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


@dataclass
class KernelResult:
    """Section 19. Every kernel execution produces exactly this."""

    execution_id: str
    status: ExecutionStatus = ExecutionStatus.FAILED
    goal: str = ""
    steps: list[StepRecord] = field(default_factory=list)
    duration_ms: int = 0
    verification: VerificationState = VerificationState.UNKNOWN
    artifacts: list[Artifact] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    error_code: KernelError | None = None
    device: str = "local"
    kind: ExecutionKind = ExecutionKind.DIRECT
    skill_id: str = ""
    workflow_id: str = ""
    tools: list[str] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    state: KernelState = KernelState.CREATED
    created_at: str = field(default_factory=_now)
    finished_at: str = ""

    @property
    def ok(self) -> bool:
        return self.status is ExecutionStatus.SUCCESS

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "status": self.status.value,
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "duration_ms": self.duration_ms,
            "verification": self.verification.value,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "errors": [e[:300] for e in self.errors],
            "error_code": self.error_code.value if self.error_code else None,
            "device": self.device or "local",
            "kind": self.kind.value,
            "skill_id": self.skill_id,
            "workflow_id": self.workflow_id,
            "tools": self.tools,
            "telemetry": self.telemetry,
            "output": self.output,
            "state": self.state.value,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


# ---------------------------------------------------------------------------
# Execution context (section 2)
# ---------------------------------------------------------------------------


@dataclass
class KernelExecutionContext:
    """Everything one execution carries.

    Deliberately not on this object: API keys, credentials, device secrets, or
    anything the audit and telemetry layers would then have to redact. The
    kernel reaches for a secret through the subsystem that owns it, at the
    moment it is needed, and never copies it here.
    """

    execution_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    task_id: str = ""
    user_id: str = "local"
    source_device: str = ""
    target_device: str = ""
    source: str = "text"          # text | voice | api | workflow | schedule
    kind: ExecutionKind = ExecutionKind.DIRECT

    request: str = ""
    intent: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    workflow: str = ""
    skill: str = ""
    plan: KernelPlan = field(default_factory=KernelPlan)
    permissions: list[str] = field(default_factory=list)
    policy: dict[str, Any] = field(default_factory=dict)
    risk: RiskLevel = RiskLevel.SAFE
    state: KernelState = KernelState.CREATED
    observations: list[dict[str, Any]] = field(default_factory=list)
    verification: VerificationState = VerificationState.UNKNOWN
    artifacts: list[Artifact] = field(default_factory=list)
    limits: KernelLimits = field(default_factory=KernelLimits)
    timings: KernelTimings = field(default_factory=KernelTimings)

    resolutions: list[CapabilityResolution] = field(default_factory=list)
    results: list[ActionResult] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    timeline: list[TimelineEntry] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    error_code: KernelError | None = None

    #: Counters the limit checks read.
    tool_calls: int = 0
    retries: int = 0
    recoveries: int = 0

    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    finished_at: str = ""
    started_monotonic: float = 0.0

    #: Set when a pause was requested and honoured at a step boundary.
    paused: bool = False
    cancelled: bool = False

    def __post_init__(self) -> None:
        if not self.task_id:
            self.task_id = self.execution_id
        self.limits = self.limits.clamped()

    # -- state machine -------------------------------------------------
    def transition(self, target: KernelState, *, message: str = "", **detail: Any) -> None:
        """Move to `target`, recording it. Raises on an illegal move."""
        if not may_transition(self.state, target):
            raise InvalidTransition(self.state, target)
        previous = self.state
        self.state = target
        self.updated_at = _now()
        self.record(
            stage=target.value.lower(),
            message=message or f"{previous.value} -> {target.value}",
            ok=target is not KernelState.FAILED,
            **detail,
        )

    def record(self, *, stage: str, message: str = "", ok: bool = True, **detail: Any) -> None:
        self.timeline.append(
            TimelineEntry(
                stage=stage,
                state=self.state.value,
                message=message,
                ok=ok,
                detail={k: v for k, v in detail.items() if v is not None},
            )
        )
        self.updated_at = _now()

    # -- convenience ---------------------------------------------------
    @property
    def device(self) -> str:
        return self.target_device or "local"

    @property
    def goal(self) -> str:
        return self.plan.goal or str(self.intent.get("goal") or "") or self.request[:200]

    def add_error(self, message: str, code: KernelError | None = None) -> None:
        if message and message not in self.errors:
            self.errors.append(message[:400])
        if code is not None and self.error_code is None:
            self.error_code = code

    def to_dict(self, *, include_timeline: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "execution_id": self.execution_id,
            "task_id": self.task_id,
            "user_id": self.user_id,
            "source_device": self.source_device,
            "target_device": self.target_device,
            "device": self.device,
            "source": self.source,
            "kind": self.kind.value,
            "request": self.request[:2000],
            "intent": self.intent,
            "context": self.context,
            "workflow": self.workflow,
            "skill": self.skill,
            "plan": self.plan.to_dict(),
            "permissions": self.permissions,
            "policy": self.policy,
            "risk": int(self.risk),
            "risk_label": self.risk.label,
            "state": self.state.value,
            "observations": self.observations[-5:],
            "verification": self.verification.value,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "limits": self.limits.to_dict(),
            "timings": self.timings.to_dict(),
            "resolutions": [r.to_dict() for r in self.resolutions],
            "steps": [s.to_dict() for s in self.steps],
            "errors": self.errors,
            "error_code": self.error_code.value if self.error_code else None,
            "tool_calls": self.tool_calls,
            "retries": self.retries,
            "recoveries": self.recoveries,
            "paused": self.paused,
            "cancelled": self.cancelled,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
        }
        if include_timeline:
            data["timeline"] = [t.to_dict() for t in self.timeline]
        return data
