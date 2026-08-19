"""The workflow domain model (phase 12, steps 1, 2, 10, 17, 26).

A workflow is a *definition*; an execution is one run of it. Keeping those
separate is what makes versioning, history and restart-recovery possible — a
definition can change while a run of the previous version is still in flight,
and the run must keep the steps it started with.

Nothing here executes. This module is data and state transitions only, so the
engine, the validator and the API all reason about the same shapes. Steps name
tools from the existing registry rather than carrying code: there is no field
anywhere in this model that can hold something to evaluate, which is what makes
"never execute arbitrary AI-generated code" a property of the schema rather
than a rule someone has to remember.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from intelligence.actions import RiskLevel

#: Hard ceilings. A workflow may lower these, never raise them (step 39).
MAX_STEPS = 60
MAX_LOOP_ITERATIONS = 100
MAX_RUNTIME_SECONDS = 3600.0
MAX_RETRIES_PER_STEP = 3
MAX_PARALLEL = 4
MAX_ARTIFACTS = 200


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class WorkflowStatus(str, Enum):
    DRAFT = "draft"
    ENABLED = "enabled"
    PAUSED = "paused"
    RUNNING = "running"
    WAITING = "waiting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DISABLED = "disabled"


class ExecutionState(str, Enum):
    """One run's lifecycle (step 17)."""

    CREATED = "created"
    VALIDATING = "validating"
    READY = "ready"
    RUNNING = "running"
    WAITING_FOR_CONDITION = "waiting_for_condition"
    WAITING_FOR_PERMISSION = "waiting_for_permission"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    PAUSED = "paused"
    RECOVERING = "recovering"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {ExecutionState.COMPLETED, ExecutionState.FAILED, ExecutionState.CANCELLED}

    @property
    def waiting(self) -> bool:
        return self in {
            ExecutionState.WAITING_FOR_CONDITION,
            ExecutionState.WAITING_FOR_PERMISSION,
            ExecutionState.WAITING_FOR_APPROVAL,
            ExecutionState.PAUSED,
        }


#: Allowed transitions. Anything absent is a bug, not a shortcut — an engine
#: that can jump from CREATED to COMPLETED has skipped every safety gate.
_TRANSITIONS: dict[ExecutionState, set[ExecutionState]] = {
    ExecutionState.CREATED: {ExecutionState.VALIDATING, ExecutionState.CANCELLED},
    # WAITING_FOR_PERMISSION is reachable from VALIDATING: the definition is
    # coherent but the user has not granted what it needs, which is a legitimate
    # outcome of validation rather than a failure of it.
    ExecutionState.VALIDATING: {
        ExecutionState.READY, ExecutionState.WAITING_FOR_PERMISSION,
        ExecutionState.FAILED, ExecutionState.CANCELLED,
    },
    ExecutionState.READY: {ExecutionState.RUNNING, ExecutionState.CANCELLED},
    ExecutionState.RUNNING: {
        ExecutionState.WAITING_FOR_CONDITION, ExecutionState.WAITING_FOR_PERMISSION,
        ExecutionState.WAITING_FOR_APPROVAL, ExecutionState.PAUSED, ExecutionState.RECOVERING,
        ExecutionState.COMPLETED, ExecutionState.FAILED, ExecutionState.CANCELLED,
    },
    ExecutionState.WAITING_FOR_CONDITION: {
        ExecutionState.RUNNING, ExecutionState.FAILED, ExecutionState.CANCELLED,
    },
    ExecutionState.WAITING_FOR_PERMISSION: {
        ExecutionState.RUNNING, ExecutionState.FAILED, ExecutionState.CANCELLED,
    },
    ExecutionState.WAITING_FOR_APPROVAL: {
        ExecutionState.RUNNING, ExecutionState.FAILED, ExecutionState.CANCELLED,
    },
    ExecutionState.PAUSED: {ExecutionState.RUNNING, ExecutionState.CANCELLED},
    ExecutionState.RECOVERING: {
        ExecutionState.RUNNING, ExecutionState.FAILED, ExecutionState.CANCELLED,
    },
    ExecutionState.COMPLETED: set(),
    ExecutionState.FAILED: set(),
    ExecutionState.CANCELLED: set(),
}


def can_transition(current: ExecutionState, target: ExecutionState) -> bool:
    return target in _TRANSITIONS.get(current, set())


class TriggerType(str, Enum):
    MANUAL = "manual"
    SCHEDULE = "schedule"
    APPLICATION_EVENT = "application_event"
    FILE_EVENT = "file_event"
    SYSTEM_EVENT = "system_event"
    TASK_COMPLETED = "task_completed"
    WORKFLOW_COMPLETED = "workflow_completed"
    USER_COMMAND = "user_command"


class ScheduleKind(str, Enum):
    ONCE = "once"
    DAILY = "daily"
    WEEKDAYS = "weekdays"
    WEEKLY = "weekly"
    INTERVAL = "interval"


class StepKind(str, Enum):
    """How a node participates in the graph (step 2)."""

    ACTION = "action"
    CONDITION = "condition"
    PARALLEL = "parallel"
    LOOP = "loop"
    WAIT = "wait"
    APPROVAL = "approval"
    VERIFICATION = "verification"
    #: Phase 13: invokes a registered skill. `action` holds the skill id and
    #: `parameters` its inputs, so a skill step needs no new fields — and the
    #: engine reaches it through the same wave ordering and checkpointing.
    SKILL = "skill"


class ConditionOperator(str, Enum):
    IF = "if"
    AND = "and"
    OR = "or"
    NOT = "not"


class ConditionCheck(str, Enum):
    """The closed set of things a condition may ask (step 8).

    Closed deliberately: an open expression language is an arbitrary-code
    execution path with extra steps.
    """

    APPLICATION_RUNNING = "application_running"
    APPLICATION_NOT_RUNNING = "application_not_running"
    WINDOW_EXISTS = "window_exists"
    FILE_EXISTS = "file_exists"
    FILE_NOT_EXISTS = "file_not_exists"
    PREVIOUS_STEP_SUCCEEDED = "previous_step_succeeded"
    PREVIOUS_STEP_FAILED = "previous_step_failed"
    NETWORK_AVAILABLE = "network_available"


class Permission(str, Enum):
    FILESYSTEM_READ = "filesystem.read"
    FILESYSTEM_WRITE = "filesystem.write"
    BROWSER_READ = "browser.read"
    BROWSER_WRITE = "browser.write"
    DESKTOP_CONTROL = "desktop.control"
    NETWORK = "network"
    MICROPHONE = "microphone"
    CAMERA = "camera"
    EXTERNAL_SIDE_EFFECT = "external_side_effect"


@dataclass
class Trigger:
    type: TriggerType = TriggerType.MANUAL
    #: For SCHEDULE.
    schedule_kind: ScheduleKind | None = None
    at: str = ""              # "09:00"
    weekday: int | None = None  # 0=Monday
    interval_seconds: int = 0
    #: For event triggers: what to match. Never a pattern that can execute.
    event_name: str = ""
    path_prefix: str = ""
    extensions: list[str] = field(default_factory=list)
    application: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "schedule_kind": self.schedule_kind.value if self.schedule_kind else None,
            "at": self.at,
            "weekday": self.weekday,
            "interval_seconds": self.interval_seconds,
            "event_name": self.event_name,
            "path_prefix": self.path_prefix,
            "extensions": self.extensions,
            "application": self.application,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trigger":
        kind = data.get("schedule_kind")
        return cls(
            type=TriggerType(str(data.get("type", "manual"))),
            schedule_kind=ScheduleKind(str(kind)) if kind else None,
            at=str(data.get("at", "")),
            weekday=data.get("weekday"),
            interval_seconds=int(data.get("interval_seconds", 0) or 0),
            event_name=str(data.get("event_name", "")),
            path_prefix=str(data.get("path_prefix", "")),
            extensions=[str(e).lower() for e in data.get("extensions", [])],
            application=str(data.get("application", "")),
        )


@dataclass
class Condition:
    check: ConditionCheck
    operator: ConditionOperator = ConditionOperator.IF
    #: What the check is about — an application name, a path, a step id.
    subject: str = ""
    negate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check.value,
            "operator": self.operator.value,
            "subject": self.subject,
            "negate": self.negate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Condition":
        return cls(
            check=ConditionCheck(str(data.get("check"))),
            operator=ConditionOperator(str(data.get("operator", "if"))),
            subject=str(data.get("subject", "")),
            negate=bool(data.get("negate")),
        )


@dataclass
class RetryPolicy:
    max_attempts: int = 1
    #: Only retry when the failure looks transient. A policy refusal is never
    #: retried, which is enforced by the engine, not left to configuration.
    backoff_seconds: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {"max_attempts": self.max_attempts, "backoff_seconds": self.backoff_seconds}


@dataclass
class Verification:
    """How a step proves it worked (step 10, 12.1)."""

    method: str = "none"   # window_detection | process | filesystem | dom | visual_diff | none
    expected_state: str = ""
    timeout: float = 10.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "expected_state": self.expected_state,
            "timeout": self.timeout,
        }


@dataclass
class WorkflowStep:
    """One node. Names a registered tool; never carries code."""

    step_id: str
    kind: StepKind = StepKind.ACTION
    #: A registered tool name for ACTION steps.
    action: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    preconditions: list[Condition] = field(default_factory=list)
    postconditions: list[str] = field(default_factory=list)
    #: Step ids that must finish first. Drives the dependency graph (step 22).
    depends_on: list[str] = field(default_factory=list)
    timeout: float = 30.0
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    verification: Verification = field(default_factory=Verification)
    risk: RiskLevel = RiskLevel.LOW
    permissions: list[Permission] = field(default_factory=list)
    optional: bool = False
    #: LOOP steps only. A named location ("downloads") or "context:<key>".
    loop_over: str = ""
    max_iterations: int = 10
    #: Body steps of a loop receive the current item as *this parameter*, by
    #: plain assignment. Never string interpolation: a template would make the
    #: parameter a small expression language, and this model's whole claim is
    #: that no field in it can carry something to evaluate.
    item_parameter: str = "path"
    #: APPROVAL steps only.
    approval_prompt: str = ""
    #: Phase 14: the device this step runs on. Empty means this computer.
    #: A device *id*, never an address — where that device is reachable is the
    #: registry's business and can change without editing every workflow.
    target_device: str = ""
    #: Named locations the target device resolves for itself (phase 14, step 21).
    #: `{"path": {"location": "documents", "relative": "reports"}}`. Absolute
    #: controller paths are refused at dispatch, not silently sent.
    device_resources: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "kind": self.kind.value,
            "action": self.action,
            "parameters": self.parameters,
            "description": self.description,
            "preconditions": [c.to_dict() for c in self.preconditions],
            "postconditions": self.postconditions,
            "depends_on": self.depends_on,
            "timeout": self.timeout,
            "retry": self.retry.to_dict(),
            "verification": self.verification.to_dict(),
            "risk": self.risk.value,
            "permissions": [p.value for p in self.permissions],
            "optional": self.optional,
            "loop_over": self.loop_over,
            "max_iterations": self.max_iterations,
            "item_parameter": self.item_parameter,
            "approval_prompt": self.approval_prompt,
            "target_device": self.target_device,
            "device_resources": self.device_resources,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowStep":
        retry = data.get("retry") or {}
        verification = data.get("verification") or {}
        permissions: list[Permission] = []
        for raw in data.get("permissions", []):
            try:
                permissions.append(Permission(str(raw)))
            except ValueError:
                continue
        try:
            risk = RiskLevel(str(data.get("risk", "LOW")).upper())
        except ValueError:
            risk = RiskLevel.LOW

        return cls(
            step_id=str(data.get("step_id") or _new_id("step")),
            kind=StepKind(str(data.get("kind", "action"))),
            action=str(data.get("action", "")),
            parameters=dict(data.get("parameters") or {}),
            description=str(data.get("description", "")),
            preconditions=[Condition.from_dict(c) for c in data.get("preconditions", [])],
            postconditions=[str(p) for p in data.get("postconditions", [])],
            depends_on=[str(d) for d in data.get("depends_on", [])],
            timeout=float(data.get("timeout", 30.0) or 30.0),
            retry=RetryPolicy(
                max_attempts=int(retry.get("max_attempts", 1) or 1),
                backoff_seconds=float(retry.get("backoff_seconds", 1.0) or 1.0),
            ),
            verification=Verification(
                method=str(verification.get("method", "none")),
                expected_state=str(verification.get("expected_state", "")),
                timeout=float(verification.get("timeout", 10.0) or 10.0),
            ),
            risk=risk,
            permissions=permissions,
            optional=bool(data.get("optional")),
            loop_over=str(data.get("loop_over", "")),
            max_iterations=int(data.get("max_iterations", 10) or 10),
            item_parameter=str(data.get("item_parameter") or "path"),
            approval_prompt=str(data.get("approval_prompt", "")),
            target_device=str(data.get("target_device", "")).strip(),
            device_resources={
                str(k): {str(kk): str(vv) for kk, vv in (v or {}).items()}
                for k, v in (data.get("device_resources") or {}).items()
            },
        )


@dataclass
class ResourceLimits:
    """Step 39. Defaults are the ceilings; a workflow may only lower them."""

    max_runtime_seconds: float = MAX_RUNTIME_SECONDS
    max_steps: int = MAX_STEPS
    max_retries: int = MAX_RETRIES_PER_STEP
    max_parallel: int = MAX_PARALLEL
    max_artifacts: int = MAX_ARTIFACTS

    def clamped(self) -> "ResourceLimits":
        return ResourceLimits(
            max_runtime_seconds=min(self.max_runtime_seconds, MAX_RUNTIME_SECONDS),
            max_steps=min(self.max_steps, MAX_STEPS),
            max_retries=min(self.max_retries, MAX_RETRIES_PER_STEP),
            max_parallel=min(self.max_parallel, MAX_PARALLEL),
            max_artifacts=min(self.max_artifacts, MAX_ARTIFACTS),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_runtime_seconds": self.max_runtime_seconds,
            "max_steps": self.max_steps,
            "max_retries": self.max_retries,
            "max_parallel": self.max_parallel,
            "max_artifacts": self.max_artifacts,
        }


@dataclass
class Workflow:
    """A workflow definition. Immutable once a version is published."""

    workflow_id: str = field(default_factory=lambda: _new_id("wf"))
    name: str = ""
    description: str = ""
    version: int = 1
    status: WorkflowStatus = WorkflowStatus.DRAFT
    trigger: Trigger = field(default_factory=Trigger)
    conditions: list[Condition] = field(default_factory=list)
    steps: list[WorkflowStep] = field(default_factory=list)
    limits: ResourceLimits = field(default_factory=ResourceLimits)
    owner: str = "local"
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    #: Set when the user approved the permissions this workflow needs.
    approved_permissions: list[Permission] = field(default_factory=list)

    @property
    def required_permissions(self) -> list[Permission]:
        """Union of every step's permissions, deduplicated and ordered."""
        seen: list[Permission] = []
        for step in self.steps:
            for permission in step.permissions:
                if permission not in seen:
                    seen.append(permission)
        return seen

    @property
    def risk(self) -> RiskLevel:
        """The workflow is as risky as its riskiest step (step 14)."""
        if not self.steps:
            return RiskLevel.LOW
        return max(self.steps, key=lambda s: s.risk.numeric).risk

    @property
    def unapproved_permissions(self) -> list[Permission]:
        return [p for p in self.required_permissions if p not in self.approved_permissions]

    def step(self, step_id: str) -> WorkflowStep | None:
        return next((s for s in self.steps if s.step_id == step_id), None)

    def next_version(self) -> "Workflow":
        """A new version of this definition (step 26).

        Returns a copy rather than mutating: an execution already running holds
        the version it started with, and editing under it would change the plan
        mid-flight.
        """
        clone = Workflow.from_dict(self.to_dict())
        clone.version = self.version + 1
        clone.updated_at = _now()
        clone.status = WorkflowStatus.DRAFT
        return clone

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "status": self.status.value,
            "trigger": self.trigger.to_dict(),
            "conditions": [c.to_dict() for c in self.conditions],
            "steps": [s.to_dict() for s in self.steps],
            "limits": self.limits.to_dict(),
            "owner": self.owner,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "approved_permissions": [p.value for p in self.approved_permissions],
            "required_permissions": [p.value for p in self.required_permissions],
            "risk": self.risk.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Workflow":
        limits = data.get("limits") or {}
        approved: list[Permission] = []
        for raw in data.get("approved_permissions", []):
            try:
                approved.append(Permission(str(raw)))
            except ValueError:
                continue

        return cls(
            workflow_id=str(data.get("workflow_id") or _new_id("wf")),
            name=str(data.get("name", "")),
            description=str(data.get("description", "")),
            version=int(data.get("version", 1) or 1),
            status=WorkflowStatus(str(data.get("status", "draft"))),
            trigger=Trigger.from_dict(data.get("trigger") or {}),
            conditions=[Condition.from_dict(c) for c in data.get("conditions", [])],
            steps=[WorkflowStep.from_dict(s) for s in data.get("steps", [])],
            limits=ResourceLimits(
                max_runtime_seconds=float(limits.get("max_runtime_seconds", MAX_RUNTIME_SECONDS)),
                max_steps=int(limits.get("max_steps", MAX_STEPS)),
                max_retries=int(limits.get("max_retries", MAX_RETRIES_PER_STEP)),
                max_parallel=int(limits.get("max_parallel", MAX_PARALLEL)),
                max_artifacts=int(limits.get("max_artifacts", MAX_ARTIFACTS)),
            ).clamped(),
            owner=str(data.get("owner", "local")),
            created_at=str(data.get("created_at") or _now()),
            updated_at=str(data.get("updated_at") or _now()),
            approved_permissions=approved,
        )


@dataclass
class Artifact:
    """Something a run produced (step 24)."""

    type: str  # file | screenshot | report | url | data
    value: str
    created_by_step: str = ""
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "value": self.value[:500],
            "created_by_step": self.created_by_step,
            "created_at": self.created_at,
        }


@dataclass
class StepResult:
    step_id: str
    success: bool = False
    attempts: int = 0
    duration_ms: int = 0
    message: str = ""
    error: str = ""
    verification: str = "unknown"  # pass | fail | uncertain | unknown | skipped
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "success": self.success,
            "attempts": self.attempts,
            "duration_ms": self.duration_ms,
            "message": self.message[:300],
            "error": self.error[:300],
            "verification": self.verification,
            "skipped": self.skipped,
        }


@dataclass
class WorkflowExecution:
    """One run. Isolated state (step 38), persisted (step 18)."""

    execution_id: str = field(default_factory=lambda: _new_id("exec"))
    workflow_id: str = ""
    #: The version this run started with, so an edit cannot change it midway.
    workflow_version: int = 1
    state: ExecutionState = ExecutionState.CREATED
    current_step: str = ""
    completed_steps: list[StepResult] = field(default_factory=list)
    failed_step: StepResult | None = None
    artifacts: list[Artifact] = field(default_factory=list)
    #: Values steps pass to each other. Data only, never expressions.
    context: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    pending_approval: str = ""
    started_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    finished_at: str = ""
    triggered_by: str = "manual"
    dry_run: bool = False

    @property
    def completed_ids(self) -> set[str]:
        return {r.step_id for r in self.completed_steps}

    def transition(self, target: ExecutionState) -> tuple[bool, str]:
        """Move to `target`, or refuse and say why."""
        if target is self.state:
            return True, ""
        if not can_transition(self.state, target):
            return False, f"cannot go from {self.state.value} to {target.value}"
        self.state = target
        self.updated_at = _now()
        if target.terminal:
            self.finished_at = self.updated_at
        return True, ""

    def record(self, result: StepResult) -> None:
        self.completed_steps = [r for r in self.completed_steps if r.step_id != result.step_id]
        self.completed_steps.append(result)
        if not result.success and not result.skipped:
            self.failed_step = result
        self.updated_at = _now()

    def add_artifact(self, artifact: Artifact, *, limit: int = MAX_ARTIFACTS) -> bool:
        if len(self.artifacts) >= limit:
            return False
        self.artifacts.append(artifact)
        self.updated_at = _now()
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "workflow_id": self.workflow_id,
            "workflow_version": self.workflow_version,
            "state": self.state.value,
            "current_step": self.current_step,
            "completed_steps": [r.to_dict() for r in self.completed_steps],
            "failed_step": self.failed_step.to_dict() if self.failed_step else None,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "context": self.context,
            "error": self.error[:300],
            "pending_approval": self.pending_approval,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
            "triggered_by": self.triggered_by,
            "dry_run": self.dry_run,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowExecution":
        failed = data.get("failed_step")
        return cls(
            execution_id=str(data.get("execution_id") or _new_id("exec")),
            workflow_id=str(data.get("workflow_id", "")),
            workflow_version=int(data.get("workflow_version", 1) or 1),
            state=ExecutionState(str(data.get("state", "created"))),
            current_step=str(data.get("current_step", "")),
            completed_steps=[
                StepResult(
                    step_id=str(r.get("step_id", "")),
                    success=bool(r.get("success")),
                    attempts=int(r.get("attempts", 0) or 0),
                    duration_ms=int(r.get("duration_ms", 0) or 0),
                    message=str(r.get("message", "")),
                    error=str(r.get("error", "")),
                    verification=str(r.get("verification", "unknown")),
                    skipped=bool(r.get("skipped")),
                )
                for r in data.get("completed_steps", [])
            ],
            failed_step=(
                StepResult(step_id=str(failed.get("step_id", "")), success=False,
                           error=str(failed.get("error", "")))
                if isinstance(failed, dict) else None
            ),
            artifacts=[
                Artifact(
                    type=str(a.get("type", "data")),
                    value=str(a.get("value", "")),
                    created_by_step=str(a.get("created_by_step", "")),
                    created_at=str(a.get("created_at") or _now()),
                )
                for a in data.get("artifacts", [])
            ],
            context=dict(data.get("context") or {}),
            error=str(data.get("error", "")),
            pending_approval=str(data.get("pending_approval", "")),
            started_at=str(data.get("started_at") or _now()),
            updated_at=str(data.get("updated_at") or _now()),
            finished_at=str(data.get("finished_at", "")),
            triggered_by=str(data.get("triggered_by", "manual")),
            dry_run=bool(data.get("dry_run")),
        )
