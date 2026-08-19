"""WebSocket fan-out.

Subscribes to the agent event bus and to the audit log, and mirrors both to
every connected client. Also pushes a periodic system-stats heartbeat so the
monitor stays live without polling.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import WebSocket
from starlette.websockets import WebSocketState

from agent.events import Event, bus
from app.config import settings
from automation.processes import collect_system_stats
from security.audit import audit

log = logging.getLogger("nexus.ws")

STATS_INTERVAL_SECONDS = 3.0


class ConnectionManager:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._heartbeat: asyncio.Task[None] | None = None
        self._wired = False

    # -- wiring ----------------------------------------------------------
    def wire(self) -> None:
        """Attach to the event bus and the audit log exactly once."""
        if self._wired:
            return
        self._wired = True

        async def on_event(frame: dict[str, Any]) -> None:
            await self.broadcast(frame)

        bus.subscribe(on_event)
        audit.subscribe(self._on_audit)

    def _on_audit(self, entry: dict[str, Any]) -> None:
        """Audit records arrive from sync code; schedule the broadcast."""
        frame = {
            "type": Event.AUDIT.value,
            "task_id": entry.get("task_id"),
            "message": entry.get("message", ""),
            "timestamp": entry.get("timestamp"),
            "payload": {"event": entry.get("event"), "detail": entry.get("detail", {})},
        }
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(self.broadcast(frame))

    # -- connections ------------------------------------------------------
    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)
        log.info("client connected (%d total)", len(self._clients))

        await self.send(
            websocket,
            {
                "type": "connected",
                "message": "Nexus online",
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "payload": {
                    "config": settings.public_dict(),
                    "recent_events": bus.recent(40),
                },
            },
        )
        self._ensure_heartbeat()

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)
        log.info("client disconnected (%d remaining)", len(self._clients))

    @property
    def count(self) -> int:
        return len(self._clients)

    # -- sending ------------------------------------------------------------
    async def send(self, websocket: WebSocket, frame: dict[str, Any]) -> bool:
        if websocket.client_state is not WebSocketState.CONNECTED:
            return False
        try:
            await websocket.send_json(frame)
            return True
        except Exception:  # noqa: BLE001 - client vanished mid-send
            return False

    async def broadcast(self, frame: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self._clients)
        if not targets:
            return

        results = await asyncio.gather(
            *(self.send(ws, frame) for ws in targets), return_exceptions=True
        )
        dead = [
            ws
            for ws, ok in zip(targets, results)
            if isinstance(ok, Exception) or ok is False
        ]
        if dead:
            async with self._lock:
                for ws in dead:
                    self._clients.discard(ws)

    # -- heartbeat -----------------------------------------------------------
    def _ensure_heartbeat(self) -> None:
        if self._heartbeat is None or self._heartbeat.done():
            self._heartbeat = asyncio.create_task(self._heartbeat_loop())

    async def _heartbeat_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(STATS_INTERVAL_SECONDS)
                if not self._clients:
                    continue
                try:
                    stats = await asyncio.to_thread(collect_system_stats, True)
                except Exception as exc:  # noqa: BLE001
                    log.debug("stats collection failed: %s", exc)
                    continue
                await self.broadcast(
                    {
                        "type": Event.SYSTEM_STATS.value,
                        "task_id": None,
                        "message": "",
                        "timestamp": datetime.now(timezone.utc).isoformat(
                            timespec="milliseconds"
                        ),
                        "payload": stats,
                    }
                )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("heartbeat loop died")

    async def shutdown(self) -> None:
        if self._heartbeat is not None:
            self._heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._heartbeat
        async with self._lock:
            targets = list(self._clients)
            self._clients.clear()
        for ws in targets:
            with contextlib.suppress(Exception):
                await ws.close()


manager = ConnectionManager()
