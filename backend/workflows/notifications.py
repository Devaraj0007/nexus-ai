"""Workflow notifications (phase 12, step 31).

A workflow runs unattended. That is the point of it, and it is also the reason
notifications matter more here than for an interactive task: nobody is watching
the screen when the 9am run pauses for approval, so the pause has to reach the
user some other way.

This is a thin layer over the existing event bus rather than a second delivery
system. `agent.events.bus` already reaches the WebSocket and therefore the UI's
`NotificationCenter`; adding a parallel channel would mean two places to check
and two places to forget. What this module adds is the *vocabulary* — which
workflow situations are worth interrupting someone for, and at what severity —
plus a bounded in-memory record so the UI can show what it missed.

Deliberately not here: email, SMS, webhooks, or anything else that leaves the
machine. Phase 12 is local-first, and a notification path to the outside world
is an exfiltration path; it would need its own permission and its own review.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from agent.events import Event, bus

log = logging.getLogger("nexus.workflows.notifications")

#: How many notifications to keep for the UI to catch up on. Bounded because
#: this lives in memory and a scheduler can produce them all night.
MAX_HISTORY = 200


class NotificationKind(str, Enum):
    """The situations worth telling the user about (step 31)."""

    WORKFLOW_COMPLETED = "workflow_completed"
    WORKFLOW_FAILED = "workflow_failed"
    APPROVAL_REQUIRED = "approval_required"
    PERMISSION_REQUIRED = "permission_required"
    WORKFLOW_PAUSED = "workflow_paused"
    WORKFLOW_RECOVERY = "workflow_recovery"
    WORKFLOW_DISABLED = "workflow_disabled"


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    #: Needs an answer before anything else happens.
    ACTION_REQUIRED = "action_required"


#: Severity per kind, decided here rather than by each caller so that "failed"
#: never arrives as info because someone was in a hurry.
_SEVERITY: dict[NotificationKind, Severity] = {
    NotificationKind.WORKFLOW_COMPLETED: Severity.INFO,
    NotificationKind.WORKFLOW_FAILED: Severity.ERROR,
    NotificationKind.APPROVAL_REQUIRED: Severity.ACTION_REQUIRED,
    NotificationKind.PERMISSION_REQUIRED: Severity.ACTION_REQUIRED,
    NotificationKind.WORKFLOW_PAUSED: Severity.WARNING,
    NotificationKind.WORKFLOW_RECOVERY: Severity.WARNING,
    NotificationKind.WORKFLOW_DISABLED: Severity.WARNING,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class Notification:
    kind: NotificationKind
    title: str
    message: str
    workflow_id: str = ""
    execution_id: str = ""
    severity: Severity = Severity.INFO
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "title": self.title[:120],
            "message": self.message[:400],
            "workflow_id": self.workflow_id,
            "execution_id": self.execution_id,
            "severity": self.severity.value,
            "created_at": self.created_at,
            "action_required": self.severity is Severity.ACTION_REQUIRED,
        }


class NotificationCenter:
    """Emits to the shared bus and keeps a bounded record."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: list[Notification] = []

    async def notify(
        self,
        kind: NotificationKind,
        *,
        title: str,
        message: str,
        workflow_id: str = "",
        execution_id: str = "",
    ) -> Notification:
        notification = Notification(
            kind=kind,
            title=title,
            message=message,
            workflow_id=workflow_id,
            execution_id=execution_id,
            severity=_SEVERITY.get(kind, Severity.INFO),
        )

        with self._lock:
            self._history.append(notification)
            if len(self._history) > MAX_HISTORY:
                del self._history[: len(self._history) - MAX_HISTORY]

        # A failed emit must not fail the workflow: the run's outcome does not
        # depend on whether the UI was listening.
        try:
            await bus.emit(
                Event.NOTIFICATION,
                task_id=execution_id or None,
                message=message,
                **notification.to_dict(),
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("could not emit notification: %s", exc)

        return notification

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return [n.to_dict() for n in self._history[-limit:]]

    def clear(self) -> None:
        with self._lock:
            self._history.clear()


notifications = NotificationCenter()
