"""Interactive permission broker.

When the policy engine decides an action needs human sign-off it parks a
`PermissionRequest` here and awaits the answer. The API layer surfaces pending
requests over the WebSocket and resolves them from the UI.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from app.config import settings
from security.audit import AuditEvent, audit
from security.risk_classifier import RiskLevel


class PermissionTimeout(Exception):
    """Raised when the operator never answered a permission prompt."""


@dataclass
class PermissionRequest:
    request_id: str
    task_id: str
    tool: str
    parameters: dict[str, Any]
    risk_level: RiskLevel
    reason: str
    created_at: str
    future: asyncio.Future[bool] = field(repr=False, compare=False, default=None)  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "task_id": self.task_id,
            "tool": self.tool,
            "parameters": self.parameters,
            "risk_level": int(self.risk_level),
            "risk_label": self.risk_level.label,
            "reason": self.reason,
            "created_at": self.created_at,
        }


class PermissionBroker:
    def __init__(self) -> None:
        self._pending: dict[str, PermissionRequest] = {}
        self._lock = asyncio.Lock()
        self._notifier: Callable[[PermissionRequest], Awaitable[None]] | None = None
        # Remembered "always allow" answers, keyed by (tool, risk).
        self._session_grants: set[tuple[str, int]] = set()

    def set_notifier(self, notifier: Callable[[PermissionRequest], Awaitable[None]]) -> None:
        self._notifier = notifier

    @property
    def pending(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._pending.values()]

    def has_session_grant(self, tool: str, risk: RiskLevel) -> bool:
        return (tool, int(risk)) in self._session_grants

    async def request(
        self,
        *,
        task_id: str,
        tool: str,
        parameters: dict[str, Any],
        risk_level: RiskLevel,
        reason: str,
        timeout: float | None = None,
    ) -> bool:
        """Block until the operator answers. Returns True when approved."""
        if self.has_session_grant(tool, risk_level):
            audit.record(
                AuditEvent.PERMISSION_GRANTED,
                task_id=task_id,
                message=f"{tool} pre-approved for this session",
                detail={"tool": tool, "risk": int(risk_level)},
            )
            return True

        loop = asyncio.get_running_loop()
        req = PermissionRequest(
            request_id=uuid.uuid4().hex[:12],
            task_id=task_id,
            tool=tool,
            parameters=parameters,
            risk_level=risk_level,
            reason=reason,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            future=loop.create_future(),
        )

        async with self._lock:
            self._pending[req.request_id] = req

        audit.record(
            AuditEvent.PERMISSION_REQUESTED,
            task_id=task_id,
            message=reason,
            detail={"tool": tool, "parameters": parameters, "risk": int(risk_level)},
        )

        if self._notifier is not None:
            try:
                await self._notifier(req)
            except Exception:  # noqa: BLE001
                pass

        try:
            approved = await asyncio.wait_for(
                req.future, timeout=timeout or settings.permission_timeout_seconds
            )
        except asyncio.TimeoutError:
            approved = False
            audit.record(
                AuditEvent.PERMISSION_DENIED,
                task_id=task_id,
                message=f"Permission prompt for {tool} timed out — denying by default",
                detail={"tool": tool},
            )
        except asyncio.CancelledError:
            async with self._lock:
                self._pending.pop(req.request_id, None)
            raise
        finally:
            async with self._lock:
                self._pending.pop(req.request_id, None)

        return approved

    async def resolve(
        self, request_id: str, approved: bool, *, remember: bool = False
    ) -> bool:
        """Answer a pending prompt. Returns False if the id was unknown."""
        async with self._lock:
            req = self._pending.get(request_id)
        if req is None or req.future.done():
            return False

        if approved and remember:
            self._session_grants.add((req.tool, int(req.risk_level)))

        req.future.set_result(approved)
        audit.record(
            AuditEvent.PERMISSION_GRANTED if approved else AuditEvent.PERMISSION_DENIED,
            task_id=req.task_id,
            message=f"Operator {'approved' if approved else 'denied'} {req.tool}",
            detail={"tool": req.tool, "remember": remember},
        )
        return True

    async def cancel_task_requests(self, task_id: str) -> None:
        async with self._lock:
            targets = [r for r in self._pending.values() if r.task_id == task_id]
        for req in targets:
            if not req.future.done():
                req.future.set_result(False)

    async def cancel_all(self) -> int:
        """Deny every outstanding prompt. Used by the emergency stop, where a
        prompt left waiting would keep its task alive."""
        async with self._lock:
            targets = list(self._pending.values())
        denied = 0
        for req in targets:
            if not req.future.done():
                req.future.set_result(False)
                denied += 1
        return denied

    def clear_session_grants(self) -> None:
        self._session_grants.clear()


permission_broker = PermissionBroker()
