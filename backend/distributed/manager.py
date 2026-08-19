"""Distributed wiring (phase 14, steps 3, 7, 27, 30).

One object the API, the workflow engine and the lifespan talk to. It owns the
things that have to happen *around* distribution rather than inside it:
registering this machine as a device, keeping the heartbeat monitor running,
noticing when a device stops answering, and parking whatever was in flight on it.

The split mirrors `workflows.manager` / `workflows.engine`, and for the same
reason: `dispatch` is a function of a task and a device and has no opinion about
what else is happening on the network. The policy — how often to poll, how many
misses count as an outage, what to do about tasks on a device that vanished —
lives here in one readable place instead of being scattered as special cases.

Startup behaviour, which is where distributed systems usually get it wrong:

* Remote tasks interrupted by a shutdown are parked as WAITING_FOR_DEVICE and
  **never re-dispatched automatically**. They may already have run on the other
  machine (steps 26, 40).
* Every device comes back OFFLINE and has to prove liveness again. Believing a
  persisted ONLINE would mean dispatching into a machine that has been off for
  a week.
* Trust survives a restart; reachability does not. That is the correct pair.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import platform
from typing import Any

from app.config import settings
from distributed.capabilities import discover, discover_resources
from distributed.dispatch import dispatcher
from distributed.identity import credentials, local
from distributed.models import DeviceStatus, Heartbeat, ResourceSummary, TrustState
from distributed.observability import metrics
from distributed.pairing import broker
from distributed.protocol import Message, MessageType, guard
from distributed.registry import registry
from distributed.transport import TransportError, transports
from distributed.worker import worker

log = logging.getLogger("nexus.distributed.manager")


class DistributedManager:
    """The one object that turns distribution on and keeps it honest."""

    def __init__(self) -> None:
        self._monitor: asyncio.Task[None] | None = None
        self._started = False

    # -- startup / shutdown ------------------------------------------------

    async def startup(self) -> dict[str, Any]:
        registry.heartbeat_timeout = settings.device_heartbeat_timeout
        registry.missed_limit = settings.device_missed_heartbeats

        loaded = registry.load()
        device = await self._register_self()
        restored = dispatcher.restore()

        # This machine's own device entry is served by the in-process worker,
        # so a workflow step targeting "this computer" travels the same
        # authenticated path as one targeting another — there is no shortcut
        # branch that skips the checks for local work.
        transports.register_loopback(local.device_id, worker.handle)

        if settings.distributed_enabled:
            self._monitor = asyncio.create_task(self._monitor_loop())
        self._started = True

        summary = {
            "enabled": settings.distributed_enabled,
            "local_device": device.device_id if device else "",
            "devices": loaded,
            "trusted": len(registry.trusted()),
            "interrupted_remote_tasks": restored,
            "heartbeat_interval": settings.device_heartbeat_interval,
            "heartbeat_timeout": settings.device_heartbeat_timeout,
        }
        log.info(
            "distributed ready — %d device(s), %d trusted, %d interrupted remote task(s)",
            loaded, len(registry.trusted()), restored,
        )
        return summary

    async def shutdown(self) -> None:
        if self._monitor is not None:
            self._monitor.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._monitor
            self._monitor = None
        await transports.close()
        self._started = False

    async def _register_self(self) -> Any:
        """Register this machine, refreshing its capabilities each start.

        Capabilities are re-discovered rather than restored: a GPU can be
        unplugged and an application uninstalled between runs, and advertising
        last week's answer is how work gets sent to a machine that can no
        longer do it.
        """
        from app import version

        resources = discover_resources()
        device, _ = await registry.register(
            device_id=local.device_id,
            name=local.name,
            platform=platform.system().lower(),
            os_version=platform.version(),
            architecture=platform.machine(),
            nexus_version=version.VERSION,
            is_local=True,
            capabilities=discover(resources),
            resources=resources,
        )
        if device is not None:
            # Re-registering an existing local device refreshes description but
            # deliberately does not touch capabilities; do that explicitly.
            await registry.set_capabilities(
                local.device_id, discover(resources), resources
            )
            device.status = DeviceStatus.ONLINE
            device.last_seen = _stamp()
        return device

    # -- heartbeat monitoring (step 7) -------------------------------------

    async def _monitor_loop(self) -> None:
        interval = max(5.0, settings.device_heartbeat_interval)
        try:
            while True:
                await asyncio.sleep(interval)
                try:
                    await self.poll_once()
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 - a bad poll must not end monitoring
                    log.exception("heartbeat poll failed")
        except asyncio.CancelledError:
            raise

    async def poll_once(self) -> dict[str, Any]:
        """One heartbeat round: ask every trusted device, then age out the rest."""
        answered: list[str] = []
        silent: list[str] = []

        for device in registry.trusted():
            if device.is_local:
                device.last_seen = _stamp()
                device.status = DeviceStatus.ONLINE
                answered.append(device.device_id)
                continue

            ok = await self.probe(device.device_id)
            (answered if ok else silent).append(device.device_id)
            metrics.heartbeat_window(device.device_id, answered=ok)

        went_offline = await registry.sweep_liveness()
        parked: list[str] = []
        for device_id in went_offline:
            parked.extend(await dispatcher.on_device_offline(device_id))

        broker.sweep()
        return {
            "answered": answered,
            "silent": silent,
            "went_offline": went_offline,
            "parked_tasks": parked,
        }

    async def probe(self, device_id: str) -> bool:
        """Ask one device whether it is there. Never raises."""
        device = registry.get(device_id)
        if device is None or device.trust_state is not TrustState.TRUSTED:
            return False

        try:
            transport = transports.resolve(device)
        except TransportError as exc:
            log.debug("cannot reach %s: %s", device_id, exc.message)
            return False

        message = Message(
            type=MessageType.TASK_HEARTBEAT, device_id=local.device_id, payload={}
        )
        try:
            credentials.sign(message, device_id)
        except LookupError:
            return False

        try:
            reply = await transport.send(message, timeout=15.0)
        except Exception as exc:  # noqa: BLE001 - an unreachable device is normal
            log.debug("heartbeat to %s failed: %s", device_id, exc)
            return False

        authentic, reason = credentials.verify(reply)
        if not authentic or reply.device_id != device_id:
            log.warning(
                "a heartbeat reply claiming to be %s was refused: %s", device_id, reason
            )
            return False
        fresh, replay_reason = guard.check(reply)
        if not fresh:
            log.warning("heartbeat reply from %s refused: %s", device_id, replay_reason)
            return False

        beat = Heartbeat(
            device_id=device_id,
            status=DeviceStatus.ONLINE,
            nexus_version=str(reply.payload.get("nexus_version", "")),
            resources=ResourceSummary.from_dict(reply.payload.get("resource_summary") or {}),
            active_tasks=int(reply.payload.get("active_tasks", 0) or 0),
        )
        await registry.heartbeat(beat)

        capabilities = reply.payload.get("capabilities")
        if isinstance(capabilities, list):
            from distributed.models import DeviceCapability

            await registry.set_capabilities(
                device_id,
                [DeviceCapability.from_dict(c) for c in capabilities],
                beat.resources,
            )
        return True

    # -- status ------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        local_device = registry.local()
        return {
            "enabled": settings.distributed_enabled,
            "running": self._started,
            "monitoring": self._monitor is not None and not self._monitor.done(),
            "local_device_id": local.device_id,
            "local_device": local_device.to_dict() if local_device else None,
            "devices": len(registry.list()),
            "trusted": len(registry.trusted()),
            "online": sum(
                1 for d in registry.list() if d.status is DeviceStatus.ONLINE
            ),
            "pending_pairings": len(broker.pending()),
            "active_remote_tasks": len(dispatcher.active()),
            "heartbeat_interval": settings.device_heartbeat_interval,
            "heartbeat_timeout": settings.device_heartbeat_timeout,
            "missed_limit": settings.device_missed_heartbeats,
            "replay_cache": guard.size,
            "protocol_version": _protocol_version(),
        }


def _protocol_version() -> str:
    from distributed.protocol import PROTOCOL_VERSION

    return PROTOCOL_VERSION


def _stamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


manager = DistributedManager()
