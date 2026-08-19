"""The distributed domain model (phase 14, steps 2, 5, 8, 9, 10, 16).

Data and state transitions only. Nothing in this module executes anything, and
— exactly as in `workflows.models` — there is no field anywhere here that can
hold something to evaluate. A `RemoteTask` names a tool or a skill that must
already exist on the target device; it cannot carry code, and a device that
receives one has nothing to run except what it already had installed.

Two vocabularies that look similar and are deliberately kept apart:

``TrustState``   whether this *device* may be asked to execute anything at all.
``SkillTrust``   (phase 13) whether a *package's code* may be imported.

A device being TRUSTED says nothing about which skills it will run, and a
trusted skill on an untrusted device still runs nowhere. Collapsing the two into
one enum would make "I trust that laptop" and "I trust that code" the same
sentence, which they are not.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

#: How long a pairing request may sit unapproved (step 6).
PAIRING_TTL_SECONDS = 300.0

#: Ceilings for one remote task. A request may lower these, never raise them.
MAX_REMOTE_RUNTIME_SECONDS = 900.0
MAX_PAYLOAD_BYTES = 256_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _now_epoch() -> float:
    return datetime.now(timezone.utc).timestamp()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def parse_time(value: str) -> float:
    """An ISO timestamp as epoch seconds. 0.0 when it cannot be read."""
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------------------
# Device state
# ---------------------------------------------------------------------------


class DeviceStatus(str, Enum):
    """Where a device is right now (step 2). Derived from heartbeats."""

    ONLINE = "ONLINE"
    OFFLINE = "OFFLINE"
    CONNECTING = "CONNECTING"
    #: Reachable but declining work — paused by its own user, or resource-bound.
    UNAVAILABLE = "UNAVAILABLE"
    BLOCKED = "BLOCKED"

    @property
    def can_receive_tasks(self) -> bool:
        return self is DeviceStatus.ONLINE


class TrustState(str, Enum):
    """Whether this device may be asked to execute anything (step 5)."""

    PENDING = "PENDING"
    TRUSTED = "TRUSTED"
    REVOKED = "REVOKED"
    BLOCKED = "BLOCKED"

    @property
    def may_execute(self) -> bool:
        """Only TRUSTED. A revoked device loses access on the next check, and
        every check happens per task rather than once at connection time."""
        return self is TrustState.TRUSTED


class DeviceError(str, Enum):
    """The standard refusal codes crossing the wire (steps 11, 13)."""

    DEVICE_NOT_FOUND = "DEVICE_NOT_FOUND"
    DEVICE_UNTRUSTED = "DEVICE_UNTRUSTED"
    DEVICE_REVOKED = "DEVICE_REVOKED"
    DEVICE_BLOCKED = "DEVICE_BLOCKED"
    DEVICE_OFFLINE = "DEVICE_OFFLINE"
    AUTHENTICATION_FAILED = "AUTHENTICATION_FAILED"
    PAIRING_EXPIRED = "PAIRING_EXPIRED"
    PAIRING_INVALID = "PAIRING_INVALID"
    REPLAY_DETECTED = "REPLAY_DETECTED"
    PROTOCOL_MISMATCH = "PROTOCOL_MISMATCH"
    REMOTE_CAPABILITY_UNAVAILABLE = "REMOTE_CAPABILITY_UNAVAILABLE"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    POLICY_BLOCKED = "POLICY_BLOCKED"
    APPROVAL_DENIED = "APPROVAL_DENIED"
    RESOURCE_LIMIT = "RESOURCE_LIMIT"
    UNSAFE_PAYLOAD = "UNSAFE_PAYLOAD"
    CONFLICT = "CONFLICT"
    TRANSPORT_INSECURE = "TRANSPORT_INSECURE"
    TRANSPORT_FAILED = "TRANSPORT_FAILED"
    TIMEOUT = "TIMEOUT"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    PAUSE_UNSUPPORTED = "PAUSE_UNSUPPORTED"
    CANCELLED = "CANCELLED"


@dataclass
class DeviceCapability:
    """One thing a device says it can do (step 8).

    `available` is the device's own current answer, not a permanent property:
    a laptop advertises `gpu.nvidia` with `available=false` when the eGPU is
    unplugged, and dispatch refuses rather than sending work into a machine that
    used to be able to take it.
    """

    capability_id: str
    version: str = "1.0"
    available: bool = True
    #: Nexus permissions a task using this capability will need on the device.
    permissions: list[str] = field(default_factory=list)
    #: Free-form limits the device states about this capability — a maximum
    #: resolution, a VRAM ceiling, a list of allowed named locations.
    constraints: dict[str, Any] = field(default_factory=dict)
    #: Safe descriptive detail only. Never credentials (steps 9, 23).
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "version": self.version,
            "available": self.available,
            "permissions": list(self.permissions),
            "constraints": self.constraints,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeviceCapability":
        return cls(
            capability_id=str(data.get("capability_id", "")).strip().lower(),
            version=str(data.get("version", "1.0")),
            available=bool(data.get("available", True)),
            permissions=[str(p) for p in data.get("permissions", [])],
            constraints=dict(data.get("constraints") or {}),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class ResourceSummary:
    """What a device says about its hardware (step 9).

    Deliberately coarse. Totals and percentages answer "can this machine take
    the job", which is the only question Phase 14 asks. Process lists, user
    names, window titles and paths answer other people's questions and are not
    here — `applications` carries names of *approved* applications only, because
    that is what capability validation needs and nothing more.
    """

    cpu_cores: int = 0
    cpu_percent: float = 0.0
    memory_total_gb: float = 0.0
    memory_available_gb: float = 0.0
    disk_total_gb: float = 0.0
    disk_free_gb: float = 0.0
    gpu_available: bool = False
    gpu_vendor: str = ""
    gpu_model: str = ""
    vram_total_mb: float = 0.0
    vram_used_mb: float = 0.0
    cuda_available: bool = False
    #: Application keys this device supports, for capability validation (step 22).
    applications: list[str] = field(default_factory=list)
    collected_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_cores": self.cpu_cores,
            "cpu_percent": self.cpu_percent,
            "memory_total_gb": self.memory_total_gb,
            "memory_available_gb": self.memory_available_gb,
            "disk_total_gb": self.disk_total_gb,
            "disk_free_gb": self.disk_free_gb,
            "gpu_available": self.gpu_available,
            "gpu_vendor": self.gpu_vendor,
            "gpu_model": self.gpu_model,
            "vram_total_mb": self.vram_total_mb,
            "vram_used_mb": self.vram_used_mb,
            "cuda_available": self.cuda_available,
            "applications": list(self.applications),
            "collected_at": self.collected_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResourceSummary":
        data = data or {}
        return cls(
            cpu_cores=int(data.get("cpu_cores", 0) or 0),
            cpu_percent=float(data.get("cpu_percent", 0.0) or 0.0),
            memory_total_gb=float(data.get("memory_total_gb", 0.0) or 0.0),
            memory_available_gb=float(data.get("memory_available_gb", 0.0) or 0.0),
            disk_total_gb=float(data.get("disk_total_gb", 0.0) or 0.0),
            disk_free_gb=float(data.get("disk_free_gb", 0.0) or 0.0),
            gpu_available=bool(data.get("gpu_available")),
            gpu_vendor=str(data.get("gpu_vendor", "")),
            gpu_model=str(data.get("gpu_model", "")),
            vram_total_mb=float(data.get("vram_total_mb", 0.0) or 0.0),
            vram_used_mb=float(data.get("vram_used_mb", 0.0) or 0.0),
            cuda_available=bool(data.get("cuda_available")),
            applications=[str(a) for a in data.get("applications", [])],
            collected_at=str(data.get("collected_at") or _now()),
        )


@dataclass
class Heartbeat:
    """One liveness report (step 7)."""

    device_id: str
    timestamp: str = field(default_factory=_now)
    status: DeviceStatus = DeviceStatus.ONLINE
    nexus_version: str = ""
    resources: ResourceSummary = field(default_factory=ResourceSummary)
    #: Remote tasks the device is currently executing.
    active_tasks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "timestamp": self.timestamp,
            "status": self.status.value,
            "nexus_version": self.nexus_version,
            "resources": self.resources.to_dict(),
            "active_tasks": self.active_tasks,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Heartbeat":
        try:
            status = DeviceStatus(str(data.get("status", "ONLINE")))
        except ValueError:
            status = DeviceStatus.OFFLINE
        return cls(
            device_id=str(data.get("device_id", "")),
            timestamp=str(data.get("timestamp") or _now()),
            status=status,
            nexus_version=str(data.get("nexus_version", "")),
            resources=ResourceSummary.from_dict(data.get("resources") or {}),
            active_tasks=int(data.get("active_tasks", 0) or 0),
        )


@dataclass
class Device:
    """One Nexus computer (step 2). Persisted; never carries its credential."""

    device_id: str
    name: str = ""
    platform: str = ""
    os_version: str = ""
    architecture: str = ""
    nexus_version: str = ""
    status: DeviceStatus = DeviceStatus.OFFLINE
    trust_state: TrustState = TrustState.PENDING
    capabilities: list[DeviceCapability] = field(default_factory=list)
    resources: ResourceSummary = field(default_factory=ResourceSummary)
    #: Where the controller reaches it. Must be https/wss for a real remote.
    address: str = ""
    #: True for the machine this Nexus process is running on.
    is_local: bool = False
    last_seen: str = ""
    #: Consecutive heartbeat windows missed. One miss is not an outage (step 7).
    missed_heartbeats: int = 0
    registered_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    metadata: dict[str, Any] = field(default_factory=dict)
    last_error: str = ""

    # -- derived ---------------------------------------------------------

    @property
    def executable(self) -> bool:
        """Whether a task may be dispatched here at all."""
        return self.trust_state.may_execute and self.status.can_receive_tasks

    def capability(self, capability_id: str) -> DeviceCapability | None:
        needle = (capability_id or "").strip().lower()
        return next((c for c in self.capabilities if c.capability_id == needle), None)

    def has_capability(self, capability_id: str) -> bool:
        found = self.capability(capability_id)
        return found is not None and found.available

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "platform": self.platform,
            "os_version": self.os_version,
            "architecture": self.architecture,
            "nexus_version": self.nexus_version,
            "status": self.status.value,
            "trust_state": self.trust_state.value,
            "capabilities": [c.to_dict() for c in self.capabilities],
            "resource_summary": self.resources.to_dict(),
            "address": self.address,
            "is_local": self.is_local,
            "last_seen": self.last_seen,
            "missed_heartbeats": self.missed_heartbeats,
            "registered_at": self.registered_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
            "last_error": self.last_error[:300],
            # Derived, for the UI. Never read back as authority.
            "executable": self.executable,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Device":
        def _enum(cls_, raw, fallback):  # noqa: ANN001
            try:
                return cls_(str(raw))
            except ValueError:
                return fallback

        return cls(
            device_id=str(data.get("device_id", "")),
            name=str(data.get("name", "")),
            platform=str(data.get("platform", "")),
            os_version=str(data.get("os_version", "")),
            architecture=str(data.get("architecture", "")),
            nexus_version=str(data.get("nexus_version", "")),
            # An unreadable status degrades to OFFLINE and an unreadable trust
            # to PENDING — never to ONLINE/TRUSTED. A corrupted or hand-edited
            # record must not promote itself into being able to execute.
            status=_enum(DeviceStatus, data.get("status"), DeviceStatus.OFFLINE),
            trust_state=_enum(TrustState, data.get("trust_state"), TrustState.PENDING),
            capabilities=[
                DeviceCapability.from_dict(c) for c in data.get("capabilities", []) or []
            ],
            resources=ResourceSummary.from_dict(data.get("resource_summary") or {}),
            address=str(data.get("address", "")),
            is_local=bool(data.get("is_local")),
            last_seen=str(data.get("last_seen", "")),
            missed_heartbeats=int(data.get("missed_heartbeats", 0) or 0),
            registered_at=str(data.get("registered_at") or _now()),
            updated_at=str(data.get("updated_at") or _now()),
            metadata=dict(data.get("metadata") or {}),
            last_error=str(data.get("last_error", "")),
        )


# ---------------------------------------------------------------------------
# Pairing (step 6)
# ---------------------------------------------------------------------------


class PairingState(str, Enum):
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    DENIED = "denied"
    COMPLETED = "completed"
    EXPIRED = "expired"


@dataclass
class PairingRequest:
    """A device asking to join. Expires; never auto-approves (step 6)."""

    request_id: str = field(default_factory=lambda: _new_id("pair"))
    device_id: str = ""
    name: str = ""
    platform: str = ""
    os_version: str = ""
    architecture: str = ""
    nexus_version: str = ""
    address: str = ""
    #: Shown to the user on both machines so they can confirm they are pairing
    #: with the device in front of them and not one that shouted first.
    verification_code: str = ""
    state: PairingState = PairingState.AWAITING_APPROVAL
    created_at: str = field(default_factory=_now)
    expires_at: str = ""
    #: Fingerprint of the credential minted on approval. Never the credential.
    credential_fingerprint: str = ""

    @property
    def expired(self) -> bool:
        deadline = parse_time(self.expires_at)
        return bool(deadline) and _now_epoch() > deadline

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "device_id": self.device_id,
            "name": self.name,
            "platform": self.platform,
            "os_version": self.os_version,
            "architecture": self.architecture,
            "nexus_version": self.nexus_version,
            "address": self.address,
            "verification_code": self.verification_code,
            "state": self.state.value,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "expired": self.expired,
            "credential_fingerprint": self.credential_fingerprint,
        }


# ---------------------------------------------------------------------------
# Remote tasks (step 10)
# ---------------------------------------------------------------------------


class RemoteTaskStatus(str, Enum):
    QUEUED = "QUEUED"
    DISPATCHING = "DISPATCHING"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    #: The target went away mid-flight (step 27). Deliberately distinct from
    #: WAITING: the task is not waiting on a person, it is waiting on hardware,
    #: and only this state may be resumed by the device coming back.
    WAITING_FOR_DEVICE = "WAITING_FOR_DEVICE"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"

    @property
    def terminal(self) -> bool:
        return self in {
            RemoteTaskStatus.COMPLETED,
            RemoteTaskStatus.FAILED,
            RemoteTaskStatus.CANCELLED,
            RemoteTaskStatus.TIMEOUT,
        }

    @property
    def waiting(self) -> bool:
        return self in {RemoteTaskStatus.WAITING, RemoteTaskStatus.WAITING_FOR_DEVICE}


#: Allowed transitions. Anything absent is a bug, not a shortcut — the same
#: rule as `workflows.models._TRANSITIONS`, and for the same reason: a task
#: that can jump from QUEUED to COMPLETED has skipped every gate on the way.
_TASK_TRANSITIONS: dict[RemoteTaskStatus, set[RemoteTaskStatus]] = {
    RemoteTaskStatus.QUEUED: {
        RemoteTaskStatus.DISPATCHING, RemoteTaskStatus.WAITING,
        RemoteTaskStatus.WAITING_FOR_DEVICE, RemoteTaskStatus.CANCELLED,
        RemoteTaskStatus.FAILED,
    },
    RemoteTaskStatus.DISPATCHING: {
        RemoteTaskStatus.RUNNING, RemoteTaskStatus.WAITING_FOR_DEVICE,
        RemoteTaskStatus.FAILED, RemoteTaskStatus.CANCELLED, RemoteTaskStatus.TIMEOUT,
    },
    RemoteTaskStatus.RUNNING: {
        RemoteTaskStatus.WAITING, RemoteTaskStatus.WAITING_FOR_DEVICE,
        RemoteTaskStatus.VERIFYING, RemoteTaskStatus.COMPLETED, RemoteTaskStatus.FAILED,
        RemoteTaskStatus.CANCELLED, RemoteTaskStatus.TIMEOUT,
    },
    RemoteTaskStatus.WAITING: {
        RemoteTaskStatus.RUNNING, RemoteTaskStatus.WAITING_FOR_DEVICE,
        RemoteTaskStatus.CANCELLED, RemoteTaskStatus.FAILED, RemoteTaskStatus.TIMEOUT,
    },
    RemoteTaskStatus.WAITING_FOR_DEVICE: {
        # Only back to DISPATCHING, never straight to RUNNING: resuming means
        # re-authenticating and re-authorising against the device that returned,
        # which may not be in the state it left in.
        RemoteTaskStatus.DISPATCHING, RemoteTaskStatus.CANCELLED,
        RemoteTaskStatus.FAILED, RemoteTaskStatus.TIMEOUT,
    },
    RemoteTaskStatus.VERIFYING: {
        RemoteTaskStatus.COMPLETED, RemoteTaskStatus.FAILED, RemoteTaskStatus.CANCELLED,
    },
    RemoteTaskStatus.COMPLETED: set(),
    RemoteTaskStatus.FAILED: set(),
    RemoteTaskStatus.CANCELLED: set(),
    RemoteTaskStatus.TIMEOUT: set(),
}


def can_transition(current: RemoteTaskStatus, target: RemoteTaskStatus) -> bool:
    return target in _TASK_TRANSITIONS.get(current, set())


class TaskPriority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


@dataclass
class ResourceRef:
    """A location named the way the *target* device understands it (step 21).

    `C:\\Projects\\Nexus` on the controller means nothing on a device that keeps
    its work in `D:\\AI`. So a remote task never carries an absolute controller
    path: it carries a named location the target resolves through its own
    `automation.filesystem.named_location`, plus a relative remainder that is
    re-confined after joining.
    """

    location: str = ""        # "documents", "downloads", "sandbox", …
    relative: str = ""        # "reports/2026", never absolute, never ".."

    def to_dict(self) -> dict[str, Any]:
        return {"location": self.location, "relative": self.relative}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResourceRef":
        return cls(
            location=str((data or {}).get("location", "")).strip().lower(),
            relative=str((data or {}).get("relative", "")).strip(),
        )


@dataclass
class RemoteVerification:
    """The target device's own proof, transferred with the result (step 16)."""

    status: str = "UNKNOWN"    # PASS | FAIL | UNCERTAIN | UNKNOWN | SKIPPED
    method: str = "none"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "method": self.method, "detail": self.detail[:300]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RemoteVerification":
        data = data or {}
        return cls(
            status=str(data.get("status", "UNKNOWN")).upper(),
            method=str(data.get("method", "none")),
            detail=str(data.get("detail", "")),
        )


@dataclass
class RemoteArtifact:
    """A pointer to something the run produced (step 16).

    A reference, not the bytes. Large artifacts stay in the producing device's
    existing storage (`settings.screenshot_dir` and friends) and travel as a
    device-scoped reference, so a task message never becomes a file transfer.
    """

    type: str = "data"          # file | screenshot | report | url | data
    reference: str = ""
    device_id: str = ""
    bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "reference": self.reference[:500],
            "device_id": self.device_id,
            "bytes": self.bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RemoteArtifact":
        data = data or {}
        return cls(
            type=str(data.get("type", "data")),
            reference=str(data.get("reference", "")),
            device_id=str(data.get("device_id", "")),
            bytes=int(data.get("bytes", 0) or 0),
        )


@dataclass
class RemoteTask:
    """One unit of work one device asked another to do (step 10)."""

    task_id: str = field(default_factory=lambda: _new_id("rtask"))
    source_device: str = ""
    target_device: str = ""
    #: Exactly one of `tool` or `skill_id` is set. Both empty is invalid, and
    #: both set is refused by the validator rather than resolved by precedence.
    tool: str = ""
    skill_id: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    #: Named locations, resolved on the target (step 21).
    resources: dict[str, ResourceRef] = field(default_factory=dict)
    workflow_id: str = ""
    workflow_execution_id: str = ""
    workflow_step_id: str = ""
    requested_capabilities: list[str] = field(default_factory=list)
    required_permissions: list[str] = field(default_factory=list)
    priority: TaskPriority = TaskPriority.NORMAL
    status: RemoteTaskStatus = RemoteTaskStatus.QUEUED
    timeout: float = 120.0
    #: True once the user approved a high-risk remote action (step 20).
    approved: bool = False
    approval_scope: str = ""     # "once" | "session" | ""
    risk: str = "LOW"
    created_at: str = field(default_factory=_now)
    started_at: str = ""
    completed_at: str = ""
    output: dict[str, Any] = field(default_factory=dict)
    verification: RemoteVerification = field(default_factory=RemoteVerification)
    artifacts: list[RemoteArtifact] = field(default_factory=list)
    error: str = ""
    error_code: DeviceError | None = None
    #: Bumped on every dispatch attempt. Side-effecting work is never
    #: re-dispatched automatically (step 26); this counts deliberate resumes.
    attempts: int = 0
    #: Set when the worker acknowledged the task, so a resume can ask about it
    #: rather than assuming it never started.
    remote_execution_id: str = ""

    @property
    def kind(self) -> str:
        return "skill" if self.skill_id else "tool"

    @property
    def action(self) -> str:
        return self.skill_id or self.tool

    def transition(self, target: RemoteTaskStatus) -> tuple[bool, str]:
        if target is self.status:
            return True, ""
        if not can_transition(self.status, target):
            return False, f"cannot go from {self.status.value} to {target.value}"
        self.status = target
        if target is RemoteTaskStatus.RUNNING and not self.started_at:
            self.started_at = _now()
        if target.terminal:
            self.completed_at = _now()
        return True, ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "source_device": self.source_device,
            "target_device": self.target_device,
            "tool": self.tool,
            "skill_id": self.skill_id,
            "parameters": self.parameters,
            "resources": {k: v.to_dict() for k, v in self.resources.items()},
            "workflow_id": self.workflow_id,
            "workflow_execution_id": self.workflow_execution_id,
            "workflow_step_id": self.workflow_step_id,
            "requested_capabilities": list(self.requested_capabilities),
            "required_permissions": list(self.required_permissions),
            "priority": self.priority.value,
            "status": self.status.value,
            "timeout": self.timeout,
            "approved": self.approved,
            "approval_scope": self.approval_scope,
            "risk": self.risk,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "output": self.output,
            "verification": self.verification.to_dict(),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "error": self.error[:300],
            "error_code": self.error_code.value if self.error_code else None,
            "attempts": self.attempts,
            "remote_execution_id": self.remote_execution_id,
            "kind": self.kind,
            "action": self.action,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RemoteTask":
        def _enum(cls_, raw, fallback):  # noqa: ANN001
            try:
                return cls_(str(raw))
            except ValueError:
                return fallback

        code = data.get("error_code")
        return cls(
            task_id=str(data.get("task_id") or _new_id("rtask")),
            source_device=str(data.get("source_device", "")),
            target_device=str(data.get("target_device", "")),
            tool=str(data.get("tool", "")),
            skill_id=str(data.get("skill_id", "")),
            parameters=dict(data.get("parameters") or {}),
            resources={
                str(k): ResourceRef.from_dict(v)
                for k, v in (data.get("resources") or {}).items()
            },
            workflow_id=str(data.get("workflow_id", "")),
            workflow_execution_id=str(data.get("workflow_execution_id", "")),
            workflow_step_id=str(data.get("workflow_step_id", "")),
            requested_capabilities=[str(c) for c in data.get("requested_capabilities", [])],
            required_permissions=[str(p) for p in data.get("required_permissions", [])],
            priority=_enum(TaskPriority, data.get("priority"), TaskPriority.NORMAL),
            status=_enum(RemoteTaskStatus, data.get("status"), RemoteTaskStatus.QUEUED),
            timeout=float(data.get("timeout", 120.0) or 120.0),
            approved=bool(data.get("approved")),
            approval_scope=str(data.get("approval_scope", "")),
            risk=str(data.get("risk", "LOW")),
            created_at=str(data.get("created_at") or _now()),
            started_at=str(data.get("started_at", "")),
            completed_at=str(data.get("completed_at", "")),
            output=dict(data.get("output") or {}),
            verification=RemoteVerification.from_dict(data.get("verification") or {}),
            artifacts=[RemoteArtifact.from_dict(a) for a in data.get("artifacts", []) or []],
            error=str(data.get("error", "")),
            error_code=_enum(DeviceError, code, None) if code else None,
            attempts=int(data.get("attempts", 0) or 0),
            remote_execution_id=str(data.get("remote_execution_id", "")),
        )


@dataclass
class TaskResult:
    """The structured shape a result crosses the wire in (step 16)."""

    task_id: str
    status: RemoteTaskStatus = RemoteTaskStatus.COMPLETED
    output: dict[str, Any] = field(default_factory=dict)
    verification: RemoteVerification = field(default_factory=RemoteVerification)
    artifacts: list[RemoteArtifact] = field(default_factory=list)
    error: str = ""
    error_code: DeviceError | None = None
    device_id: str = ""
    execution_id: str = ""
    duration_ms: int = 0

    @property
    def ok(self) -> bool:
        return self.status is RemoteTaskStatus.COMPLETED and not self.error_code

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status.value,
            "output": self.output,
            "verification": self.verification.to_dict(),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "error": self.error[:300],
            "error_code": self.error_code.value if self.error_code else None,
            "device_id": self.device_id,
            "execution_id": self.execution_id,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskResult":
        data = data or {}
        code = data.get("error_code")
        try:
            status = RemoteTaskStatus(str(data.get("status", "FAILED")))
        except ValueError:
            status = RemoteTaskStatus.FAILED
        error_code: DeviceError | None = None
        if code:
            try:
                error_code = DeviceError(str(code))
            except ValueError:
                error_code = DeviceError.EXECUTION_FAILED
        return cls(
            task_id=str(data.get("task_id", "")),
            status=status,
            output=dict(data.get("output") or {}),
            verification=RemoteVerification.from_dict(data.get("verification") or {}),
            artifacts=[RemoteArtifact.from_dict(a) for a in data.get("artifacts", []) or []],
            error=str(data.get("error", "")),
            error_code=error_code,
            device_id=str(data.get("device_id", "")),
            execution_id=str(data.get("execution_id", "")),
            duration_ms=int(data.get("duration_ms", 0) or 0),
        )

    @classmethod
    def failure(
        cls, task_id: str, code: DeviceError, message: str, **kwargs: Any
    ) -> "TaskResult":
        return cls(
            task_id=task_id,
            status=RemoteTaskStatus.FAILED,
            error=message,
            error_code=code,
            **kwargs,
        )
