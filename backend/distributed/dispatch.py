"""The sending side (phase 14, steps 11, 20, 24, 26, 27, 28).

`dispatch` is what a controller does; `worker` is what a device does. Keeping
them in separate modules is not tidiness — it is so that the asymmetry is
visible. Everything in this file is a *request*. Nothing in it can grant
anything on another machine.

The flow the spec asks for, in order, with the reason each step is where it is:

    validate task      cheapest, and a malformed task should never reach a wire
    validate target    a device we do not know is not asked anything
    check trust        an untrusted or revoked device is refused here, locally
    check capability   asking a machine to do what it cannot is a bug, not a try
    check permission   controller policy, before the network cost
    check conflicts    two tasks must not race on one device's desktop or files
    user approval      high-risk remote work needs a person, not a config flag
    dispatch           signed, over an authenticated channel
    observe            the reply is authenticated and replay-checked too
    verify             the device's own verdict, carried in the result
    result             structured, with references instead of payloads

Two behaviours are deliberate and easy to get wrong the other way:

**A lost device does not fail a task by default.** If the transport dies
mid-flight, the task goes to WAITING_FOR_DEVICE rather than FAILED, because we
do not know whether the work happened. Only a task that provably never started
— a refusal, an authentication failure — fails outright.

**Nothing is re-dispatched automatically.** A resume is a user action. The task
may have completed on the target before the link dropped, and replaying a
side-effecting action on somebody else's computer is precisely the wrong
recovery (steps 26, 40). Automatic rerouting to a different device is Phase 19
and is not here (step 27).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from agent.events import Event, bus
from distributed.identity import credentials, local
from distributed.models import (
    DeviceError,
    RemoteTask,
    RemoteTaskStatus,
    TaskPriority,
    TaskResult,
    ResourceRef,
)
from distributed.observability import TaskTiming, metrics
from distributed.protocol import Message, MessageType, compatible, guard
from distributed.registry import registry
from distributed.store import tasks as task_store
from distributed.transport import TransportError, transports
from security.audit import AuditEvent, audit

log = logging.getLogger("nexus.distributed.dispatch")

#: Ceiling on remote tasks in flight *per device*, independent of conflicts.
MAX_CONCURRENT_PER_DEVICE = 3

#: Ceiling across all devices, so one runaway workflow cannot saturate the fleet.
MAX_CONCURRENT_TOTAL = 12


@dataclass(frozen=True)
class Claim:
    """An exclusive resource one task holds on one device (step 28)."""

    device_id: str
    kind: str
    identifier: str = ""
    write: bool = False

    def conflicts_with(self, other: "Claim") -> bool:
        if self.device_id != other.device_id or self.kind != other.kind:
            return False
        if self.kind == "desktop" or self.kind == "browser":
            return True
        if not (self.write or other.write):
            return False  # two readers are fine
        left, right = self.identifier, other.identifier
        if not left or not right:
            return False
        return left == right or left.startswith(right + "/") or right.startswith(left + "/")


@dataclass
class DispatchResult:
    """What happened when a dispatch was requested. A refusal is a result."""

    dispatched: bool = False
    task: RemoteTask | None = None
    reason: str = ""
    error_code: DeviceError | None = None
    needs_approval: bool = False
    conflicts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dispatched": self.dispatched,
            "task": self.task.to_dict() if self.task else None,
            "task_id": self.task.task_id if self.task else "",
            "reason": self.reason,
            "error_code": self.error_code.value if self.error_code else None,
            "needs_approval": self.needs_approval,
            "conflicts": self.conflicts,
        }


class Dispatcher:
    """Creates, dispatches and tracks remote tasks."""

    def __init__(self) -> None:
        self._tasks: dict[str, RemoteTask] = {}
        self._claims: dict[str, list[Claim]] = {}
        self._lock = asyncio.Lock()

    # -- creation ---------------------------------------------------------

    async def create(
        self,
        *,
        target_device: str,
        tool: str = "",
        skill_id: str = "",
        parameters: dict[str, Any] | None = None,
        resources: dict[str, ResourceRef] | None = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        timeout: float = 120.0,
        workflow_id: str = "",
        workflow_execution_id: str = "",
        workflow_step_id: str = "",
        requested_capabilities: list[str] | None = None,
        approved: bool = False,
    ) -> RemoteTask:
        """Build and persist a QUEUED task. Dispatches nothing."""
        task = RemoteTask(
            source_device=local.device_id,
            target_device=(target_device or "").strip(),
            tool=(tool or "").strip(),
            skill_id=(skill_id or "").strip().lower(),
            parameters=dict(parameters or {}),
            resources=dict(resources or {}),
            priority=priority,
            timeout=max(1.0, min(float(timeout or 120.0), 900.0)),
            workflow_id=workflow_id,
            workflow_execution_id=workflow_execution_id,
            workflow_step_id=workflow_step_id,
            requested_capabilities=list(requested_capabilities or []),
            approved=approved,
        )
        self._tasks[task.task_id] = task
        task_store.save(task)
        task_store.record_event(
            task.task_id, "created", device_id=task.target_device, detail=task.action
        )

        await bus.emit(
            Event.REMOTE_TASK_CREATED,
            task_id=task.task_id,
            message=f"{task.action} queued for {task.target_device}",
            device_id=task.target_device,
            action=task.action,
            kind=task.kind,
        )
        return task

    # -- dispatch ----------------------------------------------------------

    async def dispatch(self, task: RemoteTask, *, force: bool = False) -> DispatchResult:
        """Run the full pre-flight and send the task. Refusals are returned."""
        from distributed.permissions import evaluate_controller

        started = time.perf_counter()

        device = registry.get(task.target_device)
        decision = evaluate_controller(task, device)
        if not decision.allowed:
            return await self._fail(
                task,
                decision.reason,
                decision.error_code or DeviceError.PERMISSION_DENIED,
                dispatched=False,
            )

        task.risk = decision.risk
        task.required_permissions = decision.missing_permissions or task.required_permissions

        # Reachability. A device may be trusted and simply not answering.
        if not device.status.can_receive_tasks:
            moved, _ = task.transition(RemoteTaskStatus.WAITING_FOR_DEVICE)
            if not moved:
                task.status = RemoteTaskStatus.WAITING_FOR_DEVICE
            task.error = f"'{device.name}' is {device.status.value}"
            task_store.save(task)
            await bus.emit(
                Event.REMOTE_TASK_WAITING,
                task_id=task.task_id,
                message=task.error,
                device_id=device.device_id,
            )
            return DispatchResult(
                False, task=task, reason=task.error, error_code=DeviceError.DEVICE_OFFLINE
            )

        # Concurrency (step 28). Never silently overwrite: a conflicting task
        # is refused with the reason, and the caller decides.
        async with self._lock:
            in_flight = [
                t for t in self._tasks.values()
                if t.target_device == device.device_id and not t.status.terminal
                and t.status not in {RemoteTaskStatus.QUEUED, RemoteTaskStatus.WAITING_FOR_DEVICE}
            ]
            if len(in_flight) >= MAX_CONCURRENT_PER_DEVICE:
                return DispatchResult(
                    False,
                    task=task,
                    reason=(
                        f"'{device.name}' is already running {len(in_flight)} remote task(s), "
                        "which is the limit"
                    ),
                    error_code=DeviceError.RESOURCE_LIMIT,
                )
            if sum(1 for t in self._tasks.values() if not t.status.terminal) >= (
                MAX_CONCURRENT_TOTAL
            ):
                return DispatchResult(
                    False, task=task,
                    reason="too many remote tasks are already in flight",
                    error_code=DeviceError.RESOURCE_LIMIT,
                )

            conflicts = self._conflicts(task)
            if conflicts and not force:
                return DispatchResult(
                    False,
                    task=task,
                    reason="; ".join(conflicts[:3]),
                    error_code=DeviceError.CONFLICT,
                    conflicts=conflicts,
                )

        # User approval (step 20), before anything crosses the network.
        if decision.requires_approval:
            approved = await self._ask_user(task, device, decision.risk)
            if not approved:
                return await self._fail(
                    task,
                    "the user did not approve this remote action",
                    DeviceError.APPROVAL_DENIED,
                    dispatched=False,
                )
            task.approved = True

        async with self._lock:
            self._claims[task.task_id] = self._claims_for(task)

        moved, reason = task.transition(RemoteTaskStatus.DISPATCHING)
        if not moved:
            return DispatchResult(
                False, task=task, reason=reason, error_code=DeviceError.EXECUTION_FAILED
            )
        task.attempts += 1
        task_store.save(task)
        dispatch_ms = int((time.perf_counter() - started) * 1000)

        audit.record(
            AuditEvent.REMOTE_TASK_DISPATCHED,
            task_id=task.task_id,
            message=f"dispatching {task.action} to '{device.name}'",
            detail={
                "task_id": task.task_id,
                "target_device": device.device_id,
                "kind": task.kind,
                "action": task.action,
                "risk": task.risk,
                # Keys only. A parameter value may be anything the user typed.
                "parameter_keys": sorted(str(k) for k in task.parameters)[:20],
                "approved": task.approved,
            },
        )
        await bus.emit(
            Event.REMOTE_TASK_DISPATCHED,
            task_id=task.task_id,
            message=f"{task.action} sent to {device.name}",
            device_id=device.device_id,
            action=task.action,
            risk=task.risk,
        )
        metrics.dispatched(device.device_id)
        task_store.record_event(
            task.task_id, "dispatched", device_id=device.device_id, detail=task.action
        )

        return await self._send(task, device, dispatch_ms)

    async def _send(
        self, task: RemoteTask, device: Any, dispatch_ms: int
    ) -> DispatchResult:
        """Put the task on the wire and settle it from the reply."""
        round_trip = time.perf_counter()
        try:
            transport = transports.resolve(device)
        except TransportError as exc:
            return await self._fail(task, exc.message, exc.code)

        message = Message(
            type=MessageType.TASK_REQUEST,
            device_id=local.device_id,
            payload={"task": task.to_dict()},
        )
        try:
            credentials.sign(message, device.device_id)
        except LookupError:
            return await self._fail(
                task,
                f"no credential is held for '{device.name}'; pair it again",
                DeviceError.AUTHENTICATION_FAILED,
            )

        moved, _ = task.transition(RemoteTaskStatus.RUNNING)
        if not moved:
            task.status = RemoteTaskStatus.RUNNING
        task_store.save(task)

        try:
            reply = await transport.send(message, timeout=task.timeout + 15.0)
        except TransportError as exc:
            # We do not know whether the work happened. That uncertainty is the
            # whole reason this state exists (steps 27, 40).
            return await self._park(task, exc.message, exc.code)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            return await self._park(
                task, f"{type(exc).__name__}: {exc}"[:200], DeviceError.TRANSPORT_FAILED
            )

        round_trip_ms = int((time.perf_counter() - round_trip) * 1000)

        # The reply is untrusted input too: authenticate it and replay-check it
        # before it is allowed to settle a task.
        ok, reason = self._authenticate_reply(reply, device.device_id)
        if not ok:
            return await self._fail(task, reason, DeviceError.AUTHENTICATION_FAILED)

        return await self._settle(task, device, reply, dispatch_ms, round_trip_ms)

    def _authenticate_reply(self, reply: Message, expected_device: str) -> tuple[bool, str]:
        if not compatible(reply.protocol_version):
            return False, f"the reply speaks protocol '{reply.protocol_version}'"
        if reply.device_id != expected_device:
            return False, (
                f"the reply claims to be from '{reply.device_id}', not '{expected_device}'"
            )
        authentic, reason = credentials.verify(reply)
        if not authentic:
            audit.record(
                AuditEvent.DEVICE_AUTH_FAILED,
                message=f"a reply from '{reply.device_id}' failed authentication",
                detail={"device_id": reply.device_id, "reason": reason},
            )
            return False, f"the reply could not be authenticated: {reason}"
        fresh, replay_reason = guard.check(reply)
        if not fresh:
            # A replayed *result* would settle a task that is still running.
            return False, f"the reply was refused: {replay_reason}"
        return True, ""

    async def _settle(
        self,
        task: RemoteTask,
        device: Any,
        reply: Message,
        dispatch_ms: int,
        round_trip_ms: int,
    ) -> DispatchResult:
        if reply.type is MessageType.TASK_REJECTED:
            code = reply.payload.get("error_code") or DeviceError.PERMISSION_DENIED.value
            reason = str(reply.payload.get("reason", "the device refused the task"))
            metrics.rejected(device.device_id)
            try:
                error = DeviceError(str(code))
            except ValueError:
                error = DeviceError.PERMISSION_DENIED
            return await self._fail(task, f"{device.name} refused: {reason}", error)

        if reply.type not in {MessageType.TASK_RESULT, MessageType.TASK_FAILED}:
            return await self._fail(
                task,
                f"the device answered with {reply.type.value}, which does not settle a task",
                DeviceError.EXECUTION_FAILED,
            )

        result = TaskResult.from_dict(reply.payload.get("result") or {})
        if result.task_id and result.task_id != task.task_id:
            return await self._fail(
                task,
                "the device returned a result for a different task",
                DeviceError.EXECUTION_FAILED,
            )

        moved, _ = task.transition(RemoteTaskStatus.VERIFYING)
        if not moved:
            task.status = RemoteTaskStatus.VERIFYING

        task.output = result.output
        task.verification = result.verification
        task.artifacts = result.artifacts
        task.remote_execution_id = result.execution_id

        # The device's own verdict decides. A result that says COMPLETED while
        # its verification says FAIL is not a success — that is the whole point
        # of carrying the verification across (pillar 1).
        verified_fail = result.verification.status == "FAIL"
        if result.ok and not verified_fail:
            task.transition(RemoteTaskStatus.COMPLETED)
            task.error = ""
            task.error_code = None
        else:
            task.error = result.error or (
                "the device reported the work did not verify"
                if verified_fail
                else "the remote task failed"
            )
            task.error_code = result.error_code or (
                DeviceError.VERIFICATION_FAILED if verified_fail else DeviceError.EXECUTION_FAILED
            )
            target = (
                RemoteTaskStatus.CANCELLED
                if result.status is RemoteTaskStatus.CANCELLED
                else RemoteTaskStatus.FAILED
            )
            moved, _ = task.transition(target)
            if not moved:
                task.status = target

        await self._release(task.task_id)
        task_store.save(task)
        task_store.finish(task)
        task_store.record_event(
            task.task_id,
            task.status.value.lower(),
            device_id=device.device_id,
            detail=task.error or task.verification.status,
        )

        metrics.record(
            TaskTiming(
                task_id=task.task_id,
                target_device=device.device_id,
                source_device=task.source_device,
                action=task.action,
                kind=task.kind,
                dispatch_ms=dispatch_ms,
                round_trip_ms=round_trip_ms,
                execution_ms=result.duration_ms,
                total_ms=dispatch_ms + round_trip_ms,
                success=task.status is RemoteTaskStatus.COMPLETED,
                error_code=task.error_code.value if task.error_code else "",
                verification=task.verification.status,
            )
        )

        completed = task.status is RemoteTaskStatus.COMPLETED
        await bus.emit(
            Event.REMOTE_TASK_COMPLETED if completed else Event.REMOTE_TASK_FAILED,
            task_id=task.task_id,
            message=(
                f"{task.action} finished on {device.name}"
                if completed
                else f"{task.action} failed on {device.name}: {task.error}"[:200]
            ),
            device_id=device.device_id,
            action=task.action,
            verification=task.verification.status,
            duration_ms=result.duration_ms,
        )

        return DispatchResult(
            dispatched=True,
            task=task,
            reason="" if completed else task.error,
            error_code=task.error_code,
        )

    # -- outcomes ----------------------------------------------------------

    async def _fail(
        self,
        task: RemoteTask,
        reason: str,
        code: DeviceError,
        *,
        dispatched: bool = True,
    ) -> DispatchResult:
        task.error = reason[:300]
        task.error_code = code
        moved, _ = task.transition(RemoteTaskStatus.FAILED)
        if not moved:
            task.status = RemoteTaskStatus.FAILED
            task.completed_at = task.completed_at or _stamp()

        await self._release(task.task_id)
        task_store.save(task)
        task_store.finish(task)
        task_store.record_event(
            task.task_id, "failed", device_id=task.target_device, detail=reason
        )

        await bus.emit(
            Event.REMOTE_TASK_FAILED,
            task_id=task.task_id,
            message=reason[:200],
            device_id=task.target_device,
            error_code=code.value,
        )
        return DispatchResult(
            dispatched=dispatched, task=task, reason=reason, error_code=code
        )

    async def _park(
        self, task: RemoteTask, reason: str, code: DeviceError
    ) -> DispatchResult:
        """The device went away mid-flight (steps 27, 40).

        The task is parked, not failed and not retried. We do not know whether
        it ran, so the safe states are "wait", "cancel" or "fail", and choosing
        between them is the user's call.
        """
        task.error = f"{reason}; the outcome on the target device is unknown"[:300]
        task.error_code = code
        moved, _ = task.transition(RemoteTaskStatus.WAITING_FOR_DEVICE)
        if not moved:
            task.status = RemoteTaskStatus.WAITING_FOR_DEVICE

        await self._release(task.task_id)
        task_store.save(task)
        task_store.record_event(
            task.task_id, "waiting_for_device", device_id=task.target_device, detail=reason
        )

        device = registry.get(task.target_device)
        if device is not None:
            # One transport failure is not proof the machine is gone; it costs a
            # missed beat, and the heartbeat monitor decides (step 7).
            device.missed_heartbeats += 1

        await bus.emit(
            Event.REMOTE_TASK_WAITING,
            task_id=task.task_id,
            message=task.error[:200],
            device_id=task.target_device,
            error_code=code.value,
        )
        return DispatchResult(
            dispatched=True, task=task, reason=task.error, error_code=code
        )

    # -- user approval (step 20) -------------------------------------------

    async def _ask_user(self, task: RemoteTask, device: Any, risk: str) -> bool:
        """Ask the operator about a high-risk remote action.

        Goes through the existing `permission_broker` rather than a second
        prompt system, so a remote approval appears in the same dialog, the same
        audit trail and the same WebSocket stream as a local one — and ALLOW /
        DENY / ALLOW ONCE map onto what that broker already implements.
        """
        from security.permissions import permission_broker
        from security.risk_classifier import RiskLevel

        level = {
            "LOW": RiskLevel.SAFE,
            "MEDIUM": RiskLevel.SENSITIVE,
            "HIGH": RiskLevel.HIGH_RISK,
            "CRITICAL": RiskLevel.HIGH_RISK,
        }.get(str(risk).upper(), RiskLevel.SENSITIVE)

        await bus.emit(
            Event.REMOTE_APPROVAL_REQUIRED,
            task_id=task.task_id,
            message=f"{task.action} on {device.name} needs your approval",
            device_id=device.device_id,
            action=task.action,
            risk=risk,
        )

        return await permission_broker.request(
            task_id=task.task_id,
            # The device is part of the identity of the thing being approved:
            # approving "delete_file on the laptop" must not silently approve
            # "delete_file on the workstation".
            tool=f"{task.action} @ {device.name}",
            parameters={
                "target_device": device.name,
                "device_id": device.device_id,
                "action": task.action,
                "kind": task.kind,
                "skill": task.skill_id,
                "permissions": task.required_permissions,
                "scope": sorted(str(k) for k in task.parameters)[:10],
                "risk": risk,
            },
            risk_level=level,
            reason=(
                f"{device.name} is being asked to run '{task.action}' "
                f"({risk} risk) on behalf of this computer."
            ),
        )

    # -- concurrency (step 28) ---------------------------------------------

    def _claims_for(self, task: RemoteTask) -> list[Claim]:
        """What this task will hold on its target device.

        Derived from the tool registry through `workflows.concurrency`, which
        already answers "what does this step touch" — asking it again here
        rather than re-deriving means the two answers cannot drift.
        """
        from workflows.concurrency import step_resources
        from workflows.models import WorkflowStep

        claims: list[Claim] = []
        if task.tool:
            step = WorkflowStep(
                step_id=task.task_id, action=task.tool, parameters=dict(task.parameters)
            )
            for resource in step_resources(step):
                claims.append(
                    Claim(
                        device_id=task.target_device,
                        kind=resource.kind.value,
                        identifier=resource.identifier,
                        write=resource.write,
                    )
                )
        else:
            # A skill's claims come from what it declared it needs, since its
            # individual tool calls are not known until it runs.
            from distributed.capabilities import Capability

            required = task.requested_capabilities
            if Capability.DESKTOP_CONTROL in required:
                claims.append(Claim(task.target_device, "desktop", "", True))
            if Capability.BROWSER in required:
                claims.append(Claim(task.target_device, "browser", "", True))

        # Named resources are device-local paths and are claimed as such.
        for ref in (task.resources or {}).values():
            identifier = f"{ref.location}/{ref.relative}".strip("/").lower()
            claims.append(Claim(task.target_device, "file", identifier, True))

        return claims

    def _conflicts(self, task: RemoteTask) -> list[str]:
        mine = self._claims_for(task)
        found: list[str] = []
        for other_id, claims in self._claims.items():
            if other_id == task.task_id:
                continue
            other_task = self._tasks.get(other_id)
            if other_task is None or other_task.status.terminal:
                continue
            for claim in claims:
                for candidate in mine:
                    if candidate.conflicts_with(claim):
                        found.append(
                            f"task {other_id} is already using "
                            f"{claim.kind}{'/' + claim.identifier if claim.identifier else ''} "
                            f"on that device"
                        )
                        break
        return found

    async def _release(self, task_id: str) -> None:
        async with self._lock:
            self._claims.pop(task_id, None)

    # -- control (steps 24, 25, 27) ----------------------------------------

    async def cancel(self, task_id: str) -> tuple[bool, str]:
        """Cancel a remote task, and confirm the device actually stopped."""
        task = self.get(task_id)
        if task is None:
            return False, "no such remote task"
        if task.status.terminal:
            return False, f"this task has already {task.status.value.lower()}"

        # Not yet on the wire: cancelling is local and certain.
        if task.status in {RemoteTaskStatus.QUEUED, RemoteTaskStatus.WAITING_FOR_DEVICE}:
            task.transition(RemoteTaskStatus.CANCELLED)
            task.error = task.error or "cancelled before it was dispatched"
            await self._release(task_id)
            task_store.save(task)
            task_store.finish(task)
            metrics.cancelled(task.target_device)
            await bus.emit(
                Event.REMOTE_TASK_CANCELLED,
                task_id=task_id,
                message="cancelled before dispatch",
                device_id=task.target_device,
            )
            return True, "cancelled before dispatch"

        device = registry.get(task.target_device)
        if device is None:
            return False, "the target device is no longer registered"

        stopped, detail = await self._control(task, device, MessageType.CANCEL_REQUEST)
        if not stopped:
            # A cancel that did not land must not be reported as one. The task
            # stays as it is and the user is told the truth.
            return False, f"the device did not confirm the task stopped: {detail}"

        task.transition(RemoteTaskStatus.CANCELLED)
        task.error = task.error or "cancelled by the operator"
        await self._release(task_id)
        task_store.save(task)
        task_store.finish(task)
        metrics.cancelled(task.target_device)
        task_store.record_event(task_id, "cancelled", device_id=device.device_id, detail=detail)

        await bus.emit(
            Event.REMOTE_TASK_CANCELLED,
            task_id=task_id,
            message=f"cancelled on {device.name}",
            device_id=device.device_id,
        )
        return True, "cancelled and confirmed stopped"

    async def pause(self, task_id: str) -> tuple[bool, str]:
        """Pause a remote task where that is actually possible (step 25).

        Before dispatch it is genuine: the task simply does not go. Once it is
        running on a device, the device is asked, and the honest answer from a
        desktop or browser action is PAUSE_UNSUPPORTED.
        """
        task = self.get(task_id)
        if task is None:
            return False, "no such remote task"
        if task.status is RemoteTaskStatus.QUEUED:
            moved, reason = task.transition(RemoteTaskStatus.WAITING)
            if not moved:
                return False, reason
            task.error = "paused before dispatch"
            task_store.save(task)
            await bus.emit(
                Event.REMOTE_TASK_WAITING,
                task_id=task_id,
                message="paused before dispatch",
                device_id=task.target_device,
            )
            return True, "paused before dispatch"

        if task.status is not RemoteTaskStatus.RUNNING:
            return False, f"a task in state {task.status.value} cannot be paused"

        device = registry.get(task.target_device)
        if device is None:
            return False, "the target device is no longer registered"

        _, detail = await self._control(task, device, MessageType.PAUSE_REQUEST)
        return False, detail or DeviceError.PAUSE_UNSUPPORTED.value

    async def resume(self, task_id: str) -> DispatchResult:
        """Re-dispatch a parked task. Always a user decision (steps 26, 27, 40).

        Only WAITING and WAITING_FOR_DEVICE can be resumed, and a resume is a
        fresh dispatch that re-authenticates and re-authorises against the
        device as it is *now* — which may have changed while it was away.
        """
        task = self.get(task_id)
        if task is None:
            return DispatchResult(False, reason="no such remote task")
        if not task.status.waiting:
            return DispatchResult(
                False,
                task=task,
                reason=f"a task in state {task.status.value} cannot be resumed",
            )

        device = registry.get(task.target_device)
        if device is None or not device.executable:
            return DispatchResult(
                False,
                task=task,
                reason=(
                    f"'{task.target_device}' is not available; the task stays parked"
                ),
                error_code=DeviceError.DEVICE_OFFLINE,
            )

        if task.status is RemoteTaskStatus.WAITING_FOR_DEVICE and task.attempts:
            # It may already have run. Say so; do not decide for the user.
            log.warning(
                "resuming remote task %s after %d attempt(s); its earlier outcome on "
                "the target is unknown",
                task_id,
                task.attempts,
            )
            task_store.record_event(
                task_id,
                "resume_requested",
                device_id=task.target_device,
                detail=f"attempt {task.attempts + 1}; earlier outcome unknown",
            )

        moved, reason = task.transition(RemoteTaskStatus.DISPATCHING)
        if not moved:
            return DispatchResult(False, task=task, reason=reason)
        # `dispatch` runs the whole pre-flight again from QUEUED, so reset to
        # the state it expects rather than half-dispatching from here.
        task.status = RemoteTaskStatus.QUEUED
        task.error = ""
        task.error_code = None
        return await self.dispatch(task)

    async def _control(
        self, task: RemoteTask, device: Any, kind: MessageType
    ) -> tuple[bool, str]:
        """Send a control message and read the device's answer."""
        try:
            transport = transports.resolve(device)
        except TransportError as exc:
            return False, exc.message

        message = Message(
            type=kind, device_id=local.device_id, payload={"task_id": task.task_id}
        )
        try:
            credentials.sign(message, device.device_id)
        except LookupError:
            return False, f"no credential is held for '{device.name}'"

        try:
            reply = await transport.send(message, timeout=30.0)
        except TransportError as exc:
            return False, exc.message

        ok, reason = self._authenticate_reply(reply, device.device_id)
        if not ok:
            return False, reason

        if reply.type is MessageType.TASK_CANCELLED:
            return bool(reply.payload.get("stopped")), str(
                reply.payload.get("detail", "")
            )
        return False, str(reply.payload.get("reason", reply.type.value))

    # -- inspection --------------------------------------------------------

    def get(self, task_id: str) -> RemoteTask | None:
        task = self._tasks.get((task_id or "").strip())
        if task is not None:
            return task
        return task_store.load(task_id)

    def active(self) -> list[RemoteTask]:
        return [t for t in self._tasks.values() if not t.status.terminal]

    def all(self, limit: int = 100) -> list[RemoteTask]:
        return sorted(self._tasks.values(), key=lambda t: t.created_at)[-limit:]

    def history(self, limit: int = 50, device_id: str = "") -> list[dict[str, Any]]:
        return task_store.history(limit=limit, device_id=device_id)

    async def on_device_offline(self, device_id: str) -> list[str]:
        """Park everything in flight for a device that went away (step 27)."""
        parked: list[str] = []
        for task in list(self._tasks.values()):
            if task.target_device != device_id or task.status.terminal:
                continue
            if task.status in {RemoteTaskStatus.RUNNING, RemoteTaskStatus.DISPATCHING}:
                await self._park(
                    task, f"'{device_id}' went offline", DeviceError.DEVICE_OFFLINE
                )
                parked.append(task.task_id)
        return parked

    def restore(self) -> int:
        """Adopt tasks the previous process left behind (step 40)."""
        restored = 0
        for task in task_store.sweep():
            self._tasks[task.task_id] = task
            restored += 1
        return restored

    def clear(self) -> None:
        self._tasks.clear()
        self._claims.clear()


def _stamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


dispatcher = Dispatcher()
