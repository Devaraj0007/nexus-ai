"""In-process event bus.

The agent publishes here; the WebSocket manager subscribes. Keeping this
decoupled means the agent never imports the transport layer.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Awaitable, Callable

log = logging.getLogger("nexus.events")


class Event(str, Enum):
    AGENT_STARTED = "agent_started"
    INTENT_DETECTED = "intent_detected"
    PLANNING = "planning"
    PLAN_CREATED = "plan_created"
    SECURITY_CHECK = "security_check"
    TOOL_SELECTED = "tool_selected"
    ACTION_STARTED = "action_started"
    ACTION_COMPLETED = "action_completed"
    ACTION_FAILED = "action_failed"
    SCREENSHOT_UPDATED = "screenshot_updated"
    OBSERVATION = "observation"
    VERIFICATION_STARTED = "verification_started"
    VERIFICATION_COMPLETED = "verification_completed"
    RECOVERY_STARTED = "recovery_started"
    PERMISSION_REQUIRED = "permission_required"
    PERMISSION_RESOLVED = "permission_resolved"
    QUESTION_ASKED = "question_asked"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    TASK_CANCELLED = "task_cancelled"
    STATUS_CHANGED = "status_changed"
    AUDIT = "audit"
    VOICE_STATE = "voice_state"
    VOICE_TRANSCRIPT = "voice_transcript"
    SPEAKING = "speaking"
    SYSTEM_STATS = "system_stats"
    NOTIFICATION = "notification"

    # ---- workflows (phase 12, step 41) --------------------------------
    # On the same bus as everything else, deliberately: a workflow step and a
    # one-off task step reach the UI, the audit log and the socket by the same
    # route, so a workflow cannot act unobserved.
    WORKFLOW_CREATED = "workflow_created"
    WORKFLOW_UPDATED = "workflow_updated"
    WORKFLOW_ENABLED = "workflow_enabled"
    WORKFLOW_DISABLED = "workflow_disabled"
    WORKFLOW_STARTED = "workflow_started"
    WORKFLOW_PAUSED = "workflow_paused"
    WORKFLOW_RESUMED = "workflow_resumed"
    WORKFLOW_STEP_STARTED = "workflow_step_started"
    WORKFLOW_STEP_COMPLETED = "workflow_step_completed"
    WORKFLOW_STEP_FAILED = "workflow_step_failed"
    WORKFLOW_WAITING = "workflow_waiting"
    WORKFLOW_APPROVAL_REQUIRED = "workflow_approval_required"
    WORKFLOW_RECOVERY_STARTED = "workflow_recovery_started"
    WORKFLOW_COMPLETED = "workflow_completed"
    WORKFLOW_FAILED = "workflow_failed"
    WORKFLOW_CANCELLED = "workflow_cancelled"

    # ---- skills (phase 13, step 22) -----------------------------------
    SKILL_INSTALLED = "skill_installed"
    SKILL_ENABLED = "skill_enabled"
    SKILL_DISABLED = "skill_disabled"
    SKILL_UPDATED = "skill_updated"
    SKILL_ROLLED_BACK = "skill_rolled_back"
    SKILL_REMOVED = "skill_removed"
    SKILL_STARTED = "skill_started"
    SKILL_COMPLETED = "skill_completed"
    SKILL_FAILED = "skill_failed"
    SKILL_PERMISSION_REQUIRED = "skill_permission_required"

    # ---- devices and remote tasks (phase 14, step 30) -----------------
    # Same bus again. A step that ran on another computer reaches the UI, the
    # audit log and the socket by exactly the route a local one does, so
    # distance buys an action no privacy.
    DEVICE_REGISTERED = "device_registered"
    DEVICE_TRUST_REQUESTED = "device_trust_requested"
    DEVICE_TRUSTED = "device_trusted"
    DEVICE_REVOKED = "device_revoked"
    DEVICE_ONLINE = "device_online"
    DEVICE_OFFLINE = "device_offline"
    DEVICE_CAPABILITIES_UPDATED = "device_capabilities_updated"
    REMOTE_TASK_CREATED = "remote_task_created"
    REMOTE_TASK_DISPATCHED = "remote_task_dispatched"
    REMOTE_TASK_STARTED = "remote_task_started"
    REMOTE_TASK_PROGRESS = "remote_task_progress"
    REMOTE_TASK_WAITING = "remote_task_waiting"
    REMOTE_TASK_COMPLETED = "remote_task_completed"
    REMOTE_TASK_FAILED = "remote_task_failed"
    REMOTE_TASK_CANCELLED = "remote_task_cancelled"
    REMOTE_APPROVAL_REQUIRED = "remote_approval_required"

    # ---- intelligence kernel (phase 15, step 20) ----------------------
    # The kernel does not get its own bus. It publishes here, beside the
    # subsystems it coordinates, so one subscriber sees the whole pipeline and
    # a kernel-driven action cannot reach the desktop unobserved by the UI or
    # the audit log.
    KERNEL_EXECUTION_CREATED = "kernel_execution_created"
    KERNEL_INTENT_RESOLVED = "kernel_intent_resolved"
    KERNEL_PLAN_CREATED = "kernel_plan_created"
    KERNEL_CAPABILITY_RESOLVED = "kernel_capability_resolved"
    KERNEL_POLICY_CHECKED = "kernel_policy_checked"
    KERNEL_PERMISSION_REQUIRED = "kernel_permission_required"
    KERNEL_EXECUTION_STARTED = "kernel_execution_started"
    KERNEL_ACTION_STARTED = "kernel_action_started"
    KERNEL_ACTION_COMPLETED = "kernel_action_completed"
    KERNEL_OBSERVATION_COMPLETED = "kernel_observation_completed"
    KERNEL_VERIFICATION_COMPLETED = "kernel_verification_completed"
    KERNEL_RECOVERY_STARTED = "kernel_recovery_started"
    KERNEL_EXECUTION_COMPLETED = "kernel_execution_completed"
    KERNEL_EXECUTION_FAILED = "kernel_execution_failed"
    KERNEL_EXECUTION_CANCELLED = "kernel_execution_cancelled"
    KERNEL_STATE_CHANGED = "kernel_state_changed"
    KERNEL_EXECUTION_PAUSED = "kernel_execution_paused"
    KERNEL_EXECUTION_RESUMED = "kernel_execution_resumed"


Subscriber = Callable[[dict[str, Any]], Awaitable[None]]


class EventBus:
    def __init__(self) -> None:
        self._subscribers: list[Subscriber] = []
        self._history: list[dict[str, Any]] = []
        self._max_history = 500

    def subscribe(self, subscriber: Subscriber) -> Callable[[], None]:
        self._subscribers.append(subscriber)

        def unsubscribe() -> None:
            if subscriber in self._subscribers:
                self._subscribers.remove(subscriber)

        return unsubscribe

    async def emit(
        self,
        event: Event | str,
        *,
        task_id: str | None = None,
        message: str = "",
        **payload: Any,
    ) -> dict[str, Any]:
        frame = {
            "type": event.value if isinstance(event, Event) else str(event),
            "task_id": task_id,
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "payload": payload,
        }

        self._history.append(frame)
        if len(self._history) > self._max_history:
            del self._history[: len(self._history) - self._max_history]

        if self._subscribers:
            results = await asyncio.gather(
                *(sub(frame) for sub in list(self._subscribers)), return_exceptions=True
            )
            for outcome in results:
                if isinstance(outcome, Exception):
                    log.debug("event subscriber failed: %s", outcome)
        return frame

    def emit_soon(self, event: Event | str, **kwargs: Any) -> None:
        """Fire-and-forget from synchronous code inside a running loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(self.emit(event, **kwargs))

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        return self._history[-limit:]


bus = EventBus()
