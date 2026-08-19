"""The one authoritative device registry (phase 14, steps 3, 5, 7, 30).

One registry, as the spec insists. It owns device records — identity, status,
trust, capabilities, resources — and it is the only thing that writes them. The
dispatcher, the worker, the API and the UI all read their answers from here
rather than keeping a second opinion.

It deliberately does not duplicate `skills.registry` or `automation.registry`.
Those own packages and tools. This owns *computers*: which ones exist, which
ones the user trusts, and which ones are answering right now.

Two rules are enforced here rather than left to callers, because both are the
kind of thing that is correct in every call site until the day someone adds a
new one:

**An unknown device is not trusted.** `register` always produces PENDING. There
is no parameter that makes it produce TRUSTED, so no future caller can pass one.
Promotion happens only through `trust`, which is a separate, audited call the
user makes.

**Revocation destroys the credential.** `revoke` and `block` delete the device's
secret, so a revoked device cannot sign a message that verifies. Access ends at
the next message rather than at the next reconnection (step 5).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from agent.events import Event, bus
from distributed.identity import credentials
from distributed.models import (
    Device,
    DeviceCapability,
    DeviceStatus,
    Heartbeat,
    ResourceSummary,
    TrustState,
    parse_time,
)
from distributed.store import devices as device_store
from distributed.store import heartbeats as heartbeat_store
from security.audit import AuditEvent, audit

log = logging.getLogger("nexus.distributed.registry")

#: How long a device may go unheard before its heartbeat is considered late.
#: Deliberately configurable (step 7) — a machine on Wi-Fi and one on a wired
#: LAN do not deserve the same patience.
DEFAULT_HEARTBEAT_TIMEOUT = 90.0

#: Late heartbeats tolerated before the device is called OFFLINE. One missed
#: beat is a dropped packet, not an outage (step 7).
DEFAULT_MISSED_LIMIT = 3


class DeviceRegistry:
    """Devices, their trust, and their liveness."""

    def __init__(self) -> None:
        self._devices: dict[str, Device] = {}
        self._lock = threading.RLock()
        self.heartbeat_timeout = DEFAULT_HEARTBEAT_TIMEOUT
        self.missed_limit = DEFAULT_MISSED_LIMIT

    # -- loading ---------------------------------------------------------

    def load(self) -> int:
        """Restore persisted devices. Tampered records are dropped."""
        with self._lock:
            self._devices.clear()
            for device in device_store.list():
                if not device.device_id:
                    continue
                # Nothing is online until it says so after this process started.
                if device.status is not DeviceStatus.BLOCKED:
                    device.status = DeviceStatus.OFFLINE
                self._devices[device.device_id] = device
        return len(self._devices)

    def clear(self) -> None:
        with self._lock:
            self._devices.clear()

    # -- registration (step 3) -------------------------------------------

    async def register(
        self,
        *,
        device_id: str,
        name: str = "",
        platform: str = "",
        os_version: str = "",
        architecture: str = "",
        nexus_version: str = "",
        address: str = "",
        is_local: bool = False,
        capabilities: list[DeviceCapability] | None = None,
        resources: ResourceSummary | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[Device | None, str]:
        """Add a device. It always arrives PENDING (step 5).

        Re-registering an existing device refreshes its description without
        touching its trust: a machine that reboots and re-announces itself must
        not be able to reset a REVOKED state by saying hello again.
        """
        device_id = (device_id or "").strip()
        if not device_id:
            return None, "a device must have an id"

        with self._lock:
            existing = self._devices.get(device_id)
            if existing is not None:
                existing.name = name or existing.name
                existing.platform = platform or existing.platform
                existing.os_version = os_version or existing.os_version
                existing.architecture = architecture or existing.architecture
                existing.nexus_version = nexus_version or existing.nexus_version
                existing.address = address or existing.address
                if capabilities is not None:
                    existing.capabilities = list(capabilities)
                if resources is not None:
                    existing.resources = resources
                if metadata:
                    existing.metadata.update(metadata)
                existing.updated_at = _stamp()
                device_store.save(existing)
                return existing, "already registered; its description was refreshed"

            device = Device(
                device_id=device_id,
                name=name or device_id,
                platform=platform,
                os_version=os_version,
                architecture=architecture,
                nexus_version=nexus_version,
                address=address,
                is_local=is_local,
                # PENDING is not a parameter. There is no argument to this
                # function that produces a trusted device.
                trust_state=TrustState.PENDING,
                status=DeviceStatus.CONNECTING if not is_local else DeviceStatus.ONLINE,
                capabilities=list(capabilities or []),
                resources=resources or ResourceSummary(),
                metadata=dict(metadata or {}),
            )
            if is_local:
                # This machine is trusted to run its own work: refusing that
                # would mean Nexus could not execute locally, which is not a
                # security property, it is a broken program.
                device.trust_state = TrustState.TRUSTED
                device.last_seen = _stamp()

            self._devices[device_id] = device
            device_store.save(device)

        audit.record(
            AuditEvent.DEVICE_REGISTERED,
            message=f"device '{device.name}' registered",
            detail={
                "device_id": device_id,
                "platform": platform,
                "trust_state": device.trust_state.value,
                "is_local": is_local,
            },
        )
        await bus.emit(
            Event.DEVICE_REGISTERED,
            message=f"{device.name} registered",
            device_id=device_id,
            trust_state=device.trust_state.value,
            is_local=is_local,
        )
        return device, ""

    def get(self, device_id: str) -> Device | None:
        return self._devices.get((device_id or "").strip())

    def list(self, *, trust: TrustState | None = None) -> list[Device]:
        devices = sorted(self._devices.values(), key=lambda d: (not d.is_local, d.name.lower()))
        if trust is not None:
            devices = [d for d in devices if d.trust_state is trust]
        return devices

    def trusted(self) -> list[Device]:
        return self.list(trust=TrustState.TRUSTED)

    def local(self) -> Device | None:
        return next((d for d in self._devices.values() if d.is_local), None)

    async def update(self, device_id: str, **fields: Any) -> tuple[bool, str]:
        """Change descriptive fields. Trust and status are not among them."""
        device = self.get(device_id)
        if device is None:
            return False, "no such device"

        allowed = {"name", "address", "nexus_version", "os_version", "metadata"}
        rejected = [k for k in fields if k not in allowed]
        for key, value in fields.items():
            if key == "metadata" and isinstance(value, dict):
                device.metadata.update(value)
            elif key in allowed:
                setattr(device, key, value)

        device.updated_at = _stamp()
        device_store.save(device)
        if rejected:
            return True, (
                "updated; ignored "
                + ", ".join(sorted(rejected))
                + " (trust and status are not editable this way)"
            )
        return True, "updated"

    async def remove(self, device_id: str) -> tuple[bool, str]:
        """Forget a device entirely, credential included."""
        device = self.get(device_id)
        if device is None:
            return False, "no such device"
        if device.is_local:
            return False, "this device cannot remove itself"

        with self._lock:
            self._devices.pop(device_id, None)
        credentials.revoke(device_id)
        device_store.delete(device_id)

        audit.record(
            AuditEvent.DEVICE_REVOKED,
            message=f"device '{device.name}' removed",
            detail={"device_id": device_id},
        )
        await bus.emit(
            Event.DEVICE_REVOKED, message=f"{device.name} removed", device_id=device_id
        )
        return True, "removed"

    # -- trust (step 5) ---------------------------------------------------

    async def trust(self, device_id: str) -> tuple[bool, str]:
        """Promote a device to TRUSTED. The only path to executing anything."""
        device = self.get(device_id)
        if device is None:
            return False, "no such device"
        if device.trust_state is TrustState.BLOCKED:
            return False, "this device is blocked; unblock it first"
        if not credentials.has(device_id) and not device.is_local:
            # Trusting a device we cannot authenticate would be a label with
            # nothing behind it: every later message from it would fail the
            # signature check anyway. Refuse now, visibly.
            return False, "this device has no credential; pair it before trusting it"

        previous = device.trust_state
        device.trust_state = TrustState.TRUSTED
        device.updated_at = _stamp()
        device_store.save(device)

        audit.record(
            AuditEvent.DEVICE_TRUSTED,
            message=f"device '{device.name}' trusted",
            detail={"device_id": device_id, "previous": previous.value},
        )
        await bus.emit(
            Event.DEVICE_TRUSTED,
            message=f"{device.name} is now trusted",
            device_id=device_id,
            previous=previous.value,
        )
        return True, "trusted"

    async def revoke(self, device_id: str) -> tuple[bool, str]:
        """Withdraw trust and destroy the credential (step 5)."""
        return await self._demote(device_id, TrustState.REVOKED, "revoked")

    async def block(self, device_id: str) -> tuple[bool, str]:
        """Refuse this device outright. Stronger than revoked: it may not pair
        again without being explicitly unblocked."""
        return await self._demote(device_id, TrustState.BLOCKED, "blocked")

    async def _demote(
        self, device_id: str, target: TrustState, verb: str
    ) -> tuple[bool, str]:
        device = self.get(device_id)
        if device is None:
            return False, "no such device"
        if device.is_local:
            return False, "this device cannot revoke itself"

        previous = device.trust_state
        device.trust_state = target
        if target is TrustState.BLOCKED:
            device.status = DeviceStatus.BLOCKED
        device.updated_at = _stamp()
        device_store.save(device)

        # The credential goes with the trust. Without this, a revoked device
        # keeps a key that verifies, and revocation would only be a label.
        credentials.revoke(device_id)

        audit.record(
            AuditEvent.DEVICE_REVOKED,
            message=f"device '{device.name}' {verb}",
            detail={"device_id": device_id, "previous": previous.value, "state": target.value},
        )
        await bus.emit(
            Event.DEVICE_REVOKED,
            message=f"{device.name} {verb}",
            device_id=device_id,
            trust_state=target.value,
        )
        return True, verb

    async def unblock(self, device_id: str) -> tuple[bool, str]:
        """Return a blocked device to PENDING. It must pair again."""
        device = self.get(device_id)
        if device is None:
            return False, "no such device"
        if device.trust_state is not TrustState.BLOCKED:
            return False, "this device is not blocked"

        device.trust_state = TrustState.PENDING
        device.status = DeviceStatus.OFFLINE
        device.updated_at = _stamp()
        device_store.save(device)
        return True, "unblocked; it is PENDING and must pair again"

    # -- capabilities (step 8) --------------------------------------------

    async def set_capabilities(
        self,
        device_id: str,
        capabilities: list[DeviceCapability],
        resources: ResourceSummary | None = None,
    ) -> tuple[bool, str]:
        """Record what a device says it can do.

        Unknown capability ids are dropped rather than stored. A device that
        invents `filesystem.write.everywhere` would otherwise sit in the
        registry advertising something no controller check understands.
        """
        from distributed.capabilities import Capability

        device = self.get(device_id)
        if device is None:
            return False, "no such device"

        accepted = [c for c in capabilities if Capability.valid(c.capability_id)]
        dropped = [
            c.capability_id for c in capabilities if not Capability.valid(c.capability_id)
        ]

        device.capabilities = accepted
        if resources is not None:
            device.resources = resources
        device.updated_at = _stamp()
        device_store.save(device)

        await bus.emit(
            Event.DEVICE_CAPABILITIES_UPDATED,
            message=f"{device.name} updated its capabilities",
            device_id=device_id,
            count=len(accepted),
            dropped=dropped[:10],
        )
        if dropped:
            return True, "updated; ignored unknown: " + ", ".join(sorted(set(dropped))[:5])
        return True, "updated"

    # -- heartbeat (step 7) ------------------------------------------------

    async def heartbeat(self, beat: Heartbeat) -> tuple[bool, str]:
        """Record a liveness report and bring the device ONLINE."""
        device = self.get(beat.device_id)
        if device is None:
            return False, "no such device"
        if device.trust_state is TrustState.BLOCKED:
            return False, "this device is blocked"

        was = device.status
        device.last_seen = beat.timestamp
        device.missed_heartbeats = 0
        device.nexus_version = beat.nexus_version or device.nexus_version
        if beat.resources.collected_at:
            device.resources = beat.resources
        device.status = (
            beat.status if beat.status in {DeviceStatus.ONLINE, DeviceStatus.UNAVAILABLE}
            else DeviceStatus.ONLINE
        )
        device.updated_at = _stamp()
        device_store.save(device)
        heartbeat_store.record(beat)

        if was is not DeviceStatus.ONLINE and device.status is DeviceStatus.ONLINE:
            await bus.emit(
                Event.DEVICE_ONLINE,
                message=f"{device.name} is online",
                device_id=device.device_id,
                previous=was.value,
            )
        return True, "recorded"

    def is_stale(self, device: Device, *, now: float | None = None) -> bool:
        """Whether this device's last heartbeat is past the timeout."""
        import time

        seen = parse_time(device.last_seen)
        if not seen:
            return device.status is DeviceStatus.ONLINE
        return (now or time.time()) - seen > self.heartbeat_timeout

    async def sweep_liveness(self) -> list[str]:
        """Age out devices that stopped answering (step 7).

        A late heartbeat increments a counter; only `missed_limit` consecutive
        misses turn into OFFLINE. That is the difference between "the Wi-Fi
        hiccuped" and "the machine is gone", and treating the first as the
        second is how a working device gets marked dead mid-task.
        """
        import time

        now = time.time()
        went_offline: list[str] = []

        for device in list(self._devices.values()):
            if device.is_local or device.status in {
                DeviceStatus.OFFLINE, DeviceStatus.BLOCKED
            }:
                continue
            if not self.is_stale(device, now=now):
                continue

            device.missed_heartbeats += 1
            if device.missed_heartbeats >= self.missed_limit:
                previous = device.status
                device.status = DeviceStatus.OFFLINE
                device.updated_at = _stamp()
                device_store.save(device)
                went_offline.append(device.device_id)
                await bus.emit(
                    Event.DEVICE_OFFLINE,
                    message=f"{device.name} stopped answering",
                    device_id=device.device_id,
                    previous=previous.value,
                    missed=device.missed_heartbeats,
                )
                log.warning(
                    "device %s marked offline after %d missed heartbeats",
                    device.device_id, device.missed_heartbeats,
                )
            else:
                device.updated_at = _stamp()
                device_store.save(device)

        return went_offline

    def snapshot(self) -> list[dict[str, Any]]:
        return [d.to_dict() for d in self.list()]


def _stamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


registry = DeviceRegistry()
