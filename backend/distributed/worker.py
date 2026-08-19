"""The receiving side (phase 14, steps 11, 12, 13, 24, 25, 37).

This is the module that makes the package's central claim true: **the target
device is the authority on what happens to the target device.**

Everything arriving here is untrusted input, including a message that
authenticates perfectly. Authentication proves *who* is asking; it says nothing
about whether they may. So an inbound `TASK_REQUEST` is checked, in this order,
before anything runs:

    parseable -> protocol compatible -> signature valid -> not a replay
              -> sender is a device we trust -> action exists here
              -> capability available here -> permissions granted here
              -> this device's policy allows it

Only then does it execute, and it executes through `agent.executor` — the same
executor a locally typed command uses. That is the whole reason a remote step
cannot do more than a local one: the policy engine, the permission broker, the
workspace confinement, the observation and the verifier all sit *below* this
module and cannot tell that the instruction came from another computer.

Prompt injection (step 37.9) is handled by the same property. Text that arrives
in a task parameter is data on its way into a tool's typed schema. Nothing here
interprets it, and no path exists from a message payload to a tool name, a
permission or a policy decision — those come from this device's registries.

Pause (step 25) is answered honestly: a desktop gesture or a browser interaction
half-completed cannot be frozen and resumed safely, so a running execution
returns PAUSE_UNSUPPORTED rather than pretending. Pausing before dispatch is the
controller's job and is genuinely supported there.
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
    RemoteArtifact,
    RemoteTask,
    RemoteTaskStatus,
    RemoteVerification,
    TaskResult,
)
from distributed.protocol import Message, MessageType, ProtocolError, compatible, guard
from security.audit import AuditEvent, audit

log = logging.getLogger("nexus.distributed.worker")

#: A task may not ask for more time than this on a device, whatever it claims.
MAX_TASK_TIMEOUT = 900.0


@dataclass
class RunningExecution:
    task_id: str
    execution_id: str
    task: asyncio.Task[Any] | None = None
    started: float = field(default_factory=time.perf_counter)
    cancelled: bool = False


class DeviceWorker:
    """Handles inbound messages for one device identity.

    `device_id` defaults to this machine's identity. It is a parameter so a
    second, independent worker can be stood up in a test to play the part of
    the other computer, exercising the real authentication and authorisation
    path rather than a mock of it.
    """

    def __init__(self, device_id: str = "", store: Any = None) -> None:
        self._device_id = device_id
        self._store = store
        self._running: dict[str, RunningExecution] = {}

    @property
    def credentials(self) -> Any:
        """This device's credential store. Its own, not the process's.

        A second worker in the same process is a second computer, and two
        computers do not share a key file.
        """
        return self._store if self._store is not None else credentials

    @property
    def device_id(self) -> str:
        return self._device_id or local.device_id

    @property
    def active(self) -> int:
        return len(self._running)

    # -- the door ---------------------------------------------------------

    async def handle(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Handle one inbound message. Never raises; always answers."""
        try:
            message = Message.from_dict(raw)
        except ProtocolError as exc:
            return self._bare_rejection(DeviceError.PROTOCOL_MISMATCH, exc.message)

        if not compatible(message.protocol_version):
            return self._reject(
                message,
                DeviceError.PROTOCOL_MISMATCH,
                f"protocol '{message.protocol_version}' is not compatible with ours",
            )

        # Authentication before anything is read out of the payload. An
        # unsigned or wrongly signed message is not parsed further.
        authentic, reason = self.credentials.verify(message)
        if not authentic:
            audit.record(
                AuditEvent.DEVICE_AUTH_FAILED,
                message=f"rejected a message from '{message.device_id}': {reason}",
                detail={
                    "device_id": message.device_id,
                    "type": message.type.value,
                    "reason": reason,
                },
            )
            return self._reject(message, DeviceError.AUTHENTICATION_FAILED, reason)

        fresh, replay_reason = guard.check(message)
        if not fresh:
            audit.record(
                AuditEvent.DEVICE_AUTH_FAILED,
                message=f"refused a stale or repeated message from '{message.device_id}'",
                detail={
                    "device_id": message.device_id,
                    "message_id": message.message_id,
                    "reason": replay_reason,
                },
            )
            return self._reject(message, DeviceError.REPLAY_DETECTED, replay_reason)

        handlers = {
            MessageType.TASK_REQUEST: self._on_task_request,
            MessageType.CANCEL_REQUEST: self._on_cancel,
            MessageType.PAUSE_REQUEST: self._on_pause,
            MessageType.RESUME_REQUEST: self._on_resume,
            MessageType.TASK_HEARTBEAT: self._on_heartbeat,
            MessageType.DEVICE_STATUS: self._on_status,
            MessageType.CAPABILITY_UPDATE: self._on_status,
        }
        handler = handlers.get(message.type)
        if handler is None:
            return self._reject(
                message,
                DeviceError.PROTOCOL_MISMATCH,
                f"this device does not accept {message.type.value}",
            )

        try:
            return await handler(message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad message must not kill the device
            log.exception("worker failed handling %s", message.type.value)
            return self._reject(
                message, DeviceError.EXECUTION_FAILED, f"{type(exc).__name__}: {exc}"[:200]
            )

    # -- task execution (steps 11, 12, 13) ---------------------------------

    async def _on_task_request(self, message: Message) -> dict[str, Any]:
        from distributed.permissions import evaluate_device

        try:
            task = RemoteTask.from_dict(message.payload.get("task") or {})
        except Exception as exc:  # noqa: BLE001
            return self._reject(
                message, DeviceError.EXECUTION_FAILED, f"unreadable task: {exc}"[:150]
            )

        if not task.task_id:
            return self._reject(message, DeviceError.EXECUTION_FAILED, "the task has no id")

        # A task id already running here is a duplicate, not a second task.
        # Answering with the running execution rather than starting another is
        # what makes a retried request idempotent (step 37.8).
        existing = self._running.get(task.task_id)
        if existing is not None:
            return self._sign(
                message.reply(
                    MessageType.TASK_ACCEPTED,
                    self.device_id,
                    task_id=task.task_id,
                    execution_id=existing.execution_id,
                    duplicate=True,
                ),
                message.device_id,
            )

        # The decision. Not the controller's — this device's.
        decision = evaluate_device(task, source_device=message.device_id)
        if not decision.allowed:
            audit.record(
                AuditEvent.REMOTE_TASK_REJECTED,
                task_id=task.task_id,
                message=f"refused {task.action} from '{message.device_id}': {decision.reason}",
                detail={
                    "task_id": task.task_id,
                    "action": task.action,
                    "denied_by": decision.denied_by,
                    "error_code": decision.error_code.value if decision.error_code else None,
                },
            )
            return self._sign(
                message.reply(
                    MessageType.TASK_REJECTED,
                    self.device_id,
                    task_id=task.task_id,
                    error_code=(
                        decision.error_code.value
                        if decision.error_code
                        else DeviceError.PERMISSION_DENIED.value
                    ),
                    reason=decision.reason,
                    decision=decision.to_dict(),
                ),
                message.device_id,
            )

        execution_id = f"rx_{task.task_id[-8:]}_{int(time.time() * 1000) % 100000}"
        running = RunningExecution(task_id=task.task_id, execution_id=execution_id)
        self._running[task.task_id] = running

        audit.record(
            AuditEvent.REMOTE_TASK_EXECUTED,
            task_id=task.task_id,
            message=f"accepted {task.action} from '{message.device_id}'",
            detail={
                "task_id": task.task_id,
                "kind": task.kind,
                "action": task.action,
                "source_device": message.device_id,
                # Parameter *keys* only. A remote parameter is caller-supplied
                # and could hold anything the other machine's user typed.
                "parameter_keys": sorted(str(k) for k in task.parameters)[:20],
                "risk": decision.risk,
            },
        )
        await bus.emit(
            Event.REMOTE_TASK_STARTED,
            task_id=task.task_id,
            message=f"{task.action} started on this device",
            device_id=self.device_id,
            source_device=message.device_id,
            action=task.action,
        )

        budget = max(1.0, min(task.timeout or 120.0, MAX_TASK_TIMEOUT))
        started = time.perf_counter()
        try:
            coroutine = (
                self._run_skill(task, execution_id)
                if task.skill_id
                else self._run_tool(task, execution_id)
            )
            running.task = asyncio.ensure_future(coroutine)
            result = await asyncio.wait_for(asyncio.shield(running.task), timeout=budget)
        except asyncio.TimeoutError:
            running.task.cancel() if running.task else None
            result = TaskResult.failure(
                task.task_id,
                DeviceError.TIMEOUT,
                f"the task exceeded its {budget:.0f}s limit on this device",
                device_id=self.device_id,
                execution_id=execution_id,
            )
            result.status = RemoteTaskStatus.TIMEOUT
        except asyncio.CancelledError:
            result = TaskResult.failure(
                task.task_id,
                DeviceError.CANCELLED,
                "the task was cancelled on this device",
                device_id=self.device_id,
                execution_id=execution_id,
            )
            result.status = RemoteTaskStatus.CANCELLED
        except Exception as exc:  # noqa: BLE001
            log.exception("remote task %s failed on this device", task.task_id)
            result = TaskResult.failure(
                task.task_id,
                DeviceError.EXECUTION_FAILED,
                f"{type(exc).__name__}: {exc}"[:200],
                device_id=self.device_id,
                execution_id=execution_id,
            )
        finally:
            self._running.pop(task.task_id, None)

        result.duration_ms = int((time.perf_counter() - started) * 1000)
        if running.cancelled and not result.status.terminal:
            result.status = RemoteTaskStatus.CANCELLED

        reply_type = MessageType.TASK_RESULT if result.ok else MessageType.TASK_FAILED
        return self._sign(
            message.reply(reply_type, self.device_id, result=result.to_dict()),
            message.device_id,
        )

    async def _run_tool(self, task: RemoteTask, execution_id: str) -> TaskResult:
        """Run a registered tool through the shared executor (step 12).

        No second tool architecture: this is `agent.executor`, the same object
        the local runtime uses, so the policy engine, permission broker,
        observation and verification all apply unchanged.
        """
        from agent.executor import executor
        from ai.schemas import PlanStep

        parameters = self._materialise(task)

        outcome = await executor.run(
            PlanStep(
                tool=task.tool,
                parameters=parameters,
                description=f"remote task from {task.source_device}",
                expectation="",
            ),
            task_id=task.task_id,
        )

        verification = RemoteVerification(
            status=(
                outcome.verification.verdict.value.upper()
                if outcome.verification is not None
                else "UNKNOWN"
            ),
            method=(
                getattr(outcome.verification, "method", "") or "executor"
                if outcome.verification is not None
                else "none"
            ),
            detail=(
                getattr(outcome.verification, "detail", "")
                if outcome.verification is not None
                else ""
            ),
        )

        if not outcome.success:
            code = DeviceError.EXECUTION_FAILED
            if outcome.policy_blocked:
                code = DeviceError.POLICY_BLOCKED
            elif outcome.permission_denied:
                code = DeviceError.PERMISSION_DENIED
            result = TaskResult.failure(
                task.task_id,
                code,
                outcome.error or "the tool failed on this device",
                device_id=self.device_id,
                execution_id=execution_id,
            )
            result.verification = verification
            return result

        data = outcome.result.get("data") if isinstance(outcome.result, dict) else {}
        return TaskResult(
            task_id=task.task_id,
            status=RemoteTaskStatus.COMPLETED,
            # Structured output only, and only what the tool itself returned.
            output={
                "message": str(outcome.result.get("message", ""))[:1000],
                "data": data if isinstance(data, dict) else {},
            },
            verification=verification,
            artifacts=self._artifacts(outcome, task),
            device_id=self.device_id,
            execution_id=execution_id,
        )

    async def _run_skill(self, task: RemoteTask, execution_id: str) -> TaskResult:
        """Run an installed skill (step 13).

        Through `skills.runner.run_skill`, which re-applies its own pre-flight:
        enabled, valid, dependencies, permissions, limits. A remote caller does
        not get to skip those, and a skill that is not installed here is never
        installed on its behalf — the answer is REMOTE_CAPABILITY_UNAVAILABLE.
        """
        from skills.runner import run_skill

        parameters = self._materialise(task)
        outcome = await run_skill(
            task.skill_id,
            parameters,
            parent_id=task.task_id,
            timeout=min(task.timeout or 120.0, MAX_TASK_TIMEOUT),
        )

        verdict = str(outcome.verification.get("verdict", "unknown")).upper()
        verification = RemoteVerification(
            status=verdict if verdict in {"PASS", "FAIL", "UNCERTAIN"} else "UNKNOWN",
            method=str(outcome.verification.get("method", "none")),
            detail=str(outcome.verification.get("detail", "")),
        )

        if not outcome.ok:
            code = DeviceError.EXECUTION_FAILED
            raw = outcome.error_code.value if outcome.error_code else ""
            if raw in {"PERMISSION_DENIED"}:
                code = DeviceError.PERMISSION_DENIED
            elif raw in {"CAPABILITY_UNAVAILABLE", "SKILL_NOT_FOUND", "SKILL_DISABLED",
                         "DEPENDENCY_MISSING", "TOOL_UNAVAILABLE"}:
                code = DeviceError.REMOTE_CAPABILITY_UNAVAILABLE
            elif raw == "VERIFICATION_FAILED":
                code = DeviceError.VERIFICATION_FAILED
            elif raw == "TIMEOUT":
                code = DeviceError.TIMEOUT

            result = TaskResult.failure(
                task.task_id,
                code,
                "; ".join(outcome.errors)[:250] or "the skill failed on this device",
                device_id=self.device_id,
                execution_id=execution_id,
            )
            result.verification = verification
            return result

        return TaskResult(
            task_id=task.task_id,
            status=RemoteTaskStatus.COMPLETED,
            output=dict(outcome.output),
            verification=verification,
            device_id=self.device_id,
            execution_id=execution_id,
        )

    def _materialise(self, task: RemoteTask) -> dict[str, Any]:
        """Resolve device-specific references into real parameters (step 21).

        Each `ResourceRef` becomes a path *this* machine computed, through its
        own named locations and its own confinement. A controller never gets to
        say where on this disk something is.
        """
        from distributed.permissions import resolve_reference

        parameters = dict(task.parameters)
        for name, ref in (task.resources or {}).items():
            parameters[name] = str(resolve_reference(ref))
        return parameters

    def _artifacts(self, outcome: Any, task: RemoteTask) -> list[RemoteArtifact]:
        """References to what the run produced (step 16).

        A reference and a size, never the bytes. A screenshot stays in this
        device's screenshot directory; the controller receives a device-scoped
        pointer to it and fetches it separately if it wants it.
        """
        found: list[RemoteArtifact] = []
        result = getattr(outcome, "result", None) or {}
        evidence = result.get("evidence") if isinstance(result, dict) else None
        if isinstance(evidence, str) and evidence.strip():
            size = 0
            try:
                from pathlib import Path

                size = Path(evidence).stat().st_size
            except OSError:
                size = 0
            found.append(
                RemoteArtifact(
                    type="screenshot",
                    # The file name only. The absolute path is this device's
                    # business and means nothing on the controller anyway.
                    reference=evidence.replace("\\", "/").split("/")[-1],
                    device_id=self.device_id,
                    bytes=size,
                )
            )
        return found

    # -- control (steps 24, 25) --------------------------------------------

    async def _on_cancel(self, message: Message) -> dict[str, Any]:
        """Stop a running task and confirm it actually stopped (step 24)."""
        task_id = str(message.payload.get("task_id", ""))
        running = self._running.get(task_id)
        if running is None:
            return self._sign(
                message.reply(
                    MessageType.TASK_CANCELLED,
                    self.device_id,
                    task_id=task_id,
                    stopped=False,
                    detail="this device is not running that task",
                ),
                message.device_id,
            )

        running.cancelled = True
        if running.task is not None:
            running.task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(running.task), timeout=10.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            except Exception:  # noqa: BLE001 - the execution's own failure is fine here
                pass

        # Verified rather than assumed: a cancelled task that kept running is
        # exactly the failure this message exists to prevent.
        stopped = running.task is None or running.task.done()
        self._running.pop(task_id, None)
        return self._sign(
            message.reply(
                MessageType.TASK_CANCELLED,
                self.device_id,
                task_id=task_id,
                stopped=stopped,
                detail="stopped" if stopped else "the task did not stop within 10s",
            ),
            message.device_id,
        )

    async def _on_pause(self, message: Message) -> dict[str, Any]:
        """Answer a pause request honestly (step 25).

        A half-finished desktop gesture or browser interaction cannot be frozen
        and picked up later without the machine having moved in between. So a
        *running* execution is not pausable, and this says so rather than
        returning a paused state it cannot honour.
        """
        task_id = str(message.payload.get("task_id", ""))
        return self._sign(
            message.reply(
                MessageType.TASK_REJECTED,
                self.device_id,
                task_id=task_id,
                error_code=DeviceError.PAUSE_UNSUPPORTED.value,
                reason=(
                    "a running remote execution cannot be paused safely on this device; "
                    "cancel it, or pause it on the controller before it is dispatched"
                ),
            ),
            message.device_id,
        )

    async def _on_resume(self, message: Message) -> dict[str, Any]:
        task_id = str(message.payload.get("task_id", ""))
        return self._sign(
            message.reply(
                MessageType.TASK_REJECTED,
                self.device_id,
                task_id=task_id,
                error_code=DeviceError.PAUSE_UNSUPPORTED.value,
                reason="nothing is paused on this device; a resume is a fresh dispatch",
            ),
            message.device_id,
        )

    # -- status ------------------------------------------------------------

    async def _on_heartbeat(self, message: Message) -> dict[str, Any]:
        from distributed.capabilities import advertisement

        return self._sign(
            message.reply(
                MessageType.TASK_HEARTBEAT,
                self.device_id,
                **advertisement(),
                active_tasks=self.active,
                status="ONLINE",
            ),
            message.device_id,
        )

    async def _on_status(self, message: Message) -> dict[str, Any]:
        from distributed.capabilities import advertisement

        return self._sign(
            message.reply(
                MessageType.DEVICE_STATUS,
                self.device_id,
                **advertisement(),
                active_tasks=self.active,
                status="ONLINE",
            ),
            message.device_id,
        )

    # -- replies -----------------------------------------------------------

    def _sign(self, message: Message, peer_id: str) -> dict[str, Any]:
        """Sign a reply for the peer that sent us the request.

        The key is filed under *their* id, not ours — see `CredentialStore`.
        A reply that cannot be signed still goes out: the controller will refuse
        it, which is the correct outcome and a clearer symptom than silence.
        """
        try:
            self.credentials.sign(message, peer_id)
        except LookupError:
            log.debug("no credential to sign a reply to '%s'", peer_id)
        return message.to_dict()

    def _reject(self, message: Message, code: DeviceError, reason: str) -> dict[str, Any]:
        return self._sign(
            message.reply(
                MessageType.TASK_REJECTED,
                self.device_id,
                error_code=code.value,
                reason=reason[:300],
                task_id=str(message.payload.get("task_id", "")),
            ),
            message.device_id,
        )

    def _bare_rejection(self, code: DeviceError, reason: str) -> dict[str, Any]:
        """A refusal for a message too malformed to reply to properly."""
        return Message(
            type=MessageType.TASK_REJECTED,
            device_id=self.device_id,
            payload={"error_code": code.value, "reason": reason[:300]},
        ).to_dict()


worker = DeviceWorker()
