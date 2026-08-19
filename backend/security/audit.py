"""Append-only audit log.

Every security decision and every executed action lands here. The log is
JSON-lines on disk plus a bounded in-memory ring buffer the API can serve.
Secrets are redacted before anything is written.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections import deque
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable

from app.config import settings

_REDACT_KEYS = re.compile(
    r"(api[_-]?key|token|secret|password|passwd|authorization|bearer|credential)",
    re.IGNORECASE,
)
_MAX_MEMORY_EVENTS = 2000


class AuditEvent(str, Enum):
    TASK_STARTED = "TASK_STARTED"
    INTENT_DETECTED = "INTENT_DETECTED"
    PLAN_CREATED = "PLAN_CREATED"
    PLAN_REJECTED = "PLAN_REJECTED"
    SECURITY_CHECK_PASSED = "SECURITY_CHECK_PASSED"
    SECURITY_CHECK_BLOCKED = "SECURITY_CHECK_BLOCKED"
    PERMISSION_REQUESTED = "PERMISSION_REQUESTED"
    PERMISSION_GRANTED = "PERMISSION_GRANTED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    TOOL_SELECTED = "TOOL_SELECTED"
    ACTION_STARTED = "ACTION_STARTED"
    ACTION_COMPLETED = "ACTION_COMPLETED"
    ACTION_FAILED = "ACTION_FAILED"
    OBSERVATION = "OBSERVATION"
    VERIFICATION_PASSED = "VERIFICATION_PASSED"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    HIJACK_DETECTED = "HIJACK_DETECTED"
    INJECTION_DETECTED = "INJECTION_DETECTED"
    RECOVERY_STARTED = "RECOVERY_STARTED"
    TASK_COMPLETED = "TASK_COMPLETED"
    TASK_FAILED = "TASK_FAILED"
    TASK_CANCELLED = "TASK_CANCELLED"
    AI_REQUEST = "AI_REQUEST"
    AI_RESPONSE = "AI_RESPONSE"
    AI_ERROR = "AI_ERROR"
    VOICE_EVENT = "VOICE_EVENT"
    SYSTEM = "SYSTEM"
    # Phase 13. Installing a skill and running one are separate security
    # events: the first decides what may run later, the second is one run.
    SKILL_INSTALLED = "SKILL_INSTALLED"
    SKILL_REJECTED = "SKILL_REJECTED"
    SKILL_TRUST_CHANGED = "SKILL_TRUST_CHANGED"
    SKILL_EXECUTED = "SKILL_EXECUTED"
    # Phase 14. Admitting a computer, trusting it, and letting it run one task
    # are three separate security events, and the middle one is the dangerous
    # one: it is the decision that makes every later dispatch possible.
    DEVICE_PAIRING_REQUESTED = "DEVICE_PAIRING_REQUESTED"
    DEVICE_REGISTERED = "DEVICE_REGISTERED"
    DEVICE_TRUSTED = "DEVICE_TRUSTED"
    DEVICE_REVOKED = "DEVICE_REVOKED"
    DEVICE_AUTH_FAILED = "DEVICE_AUTH_FAILED"
    REMOTE_TASK_DISPATCHED = "REMOTE_TASK_DISPATCHED"
    REMOTE_TASK_REJECTED = "REMOTE_TASK_REJECTED"
    REMOTE_TASK_EXECUTED = "REMOTE_TASK_EXECUTED"


def redact(value: Any, _depth: int = 0) -> Any:
    """Recursively strip anything that smells like a credential."""
    if _depth > 6:
        return "<truncated>"
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if _REDACT_KEYS.search(str(k)):
                out[str(k)] = "<redacted>"
            else:
                out[str(k)] = redact(v, _depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [redact(v, _depth + 1) for v in value][:50]
    if isinstance(value, str):
        if len(value) > 2000:
            return value[:2000] + f"… <+{len(value) - 2000} chars>"
        return value
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:500]


class AuditLog:
    def __init__(self) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=_MAX_MEMORY_EVENTS)
        self._lock = threading.Lock()
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []
        self._path: Path | None = None

    @property
    def path(self) -> Path:
        if self._path is None:
            day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            self._path = settings.audit_dir / f"audit-{day}.jsonl"
        return self._path

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Register a sink (used to mirror audit lines onto the WebSocket)."""
        self._subscribers.append(callback)

    def record(
        self,
        event: AuditEvent | str,
        *,
        task_id: str | None = None,
        detail: dict[str, Any] | None = None,
        message: str = "",
    ) -> dict[str, Any]:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": event.value if isinstance(event, AuditEvent) else str(event),
            "task_id": task_id,
            "message": message,
            "detail": redact(detail or {}),
        }

        with self._lock:
            self._events.append(entry)
            try:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except OSError:
                # Never let logging failure break automation.
                pass

        for sub in list(self._subscribers):
            try:
                sub(entry)
            except Exception:  # noqa: BLE001 - a bad sink must not break the log
                continue
        return entry

    def tail(self, limit: int = 200, task_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            events: Iterable[dict[str, Any]] = list(self._events)
        if task_id:
            events = [e for e in events if e.get("task_id") == task_id]
        return list(events)[-limit:]

    def clear_memory(self) -> None:
        with self._lock:
            self._events.clear()


audit = AuditLog()


async def arecord(event: AuditEvent | str, **kwargs: Any) -> dict[str, Any]:
    """Async wrapper so callers in the event loop never block on disk IO."""
    return await asyncio.to_thread(audit.record, event, **kwargs)
