"""Device pairing (phase 14, steps 6, 37.5).

The controlled way a computer joins. Four properties, each of which is the thing
that goes wrong in systems that skip it:

**Nothing is trusted for being on the network.** Discovery is not admission.
A device that announces itself creates a *request*, and a request is inert until
a human approves it. There is no code path in this module that approves one
without `approve` being called.

**Requests expire.** `PAIRING_TTL_SECONDS` after it is raised, an unapproved
request is dead and approving it fails with PAIRING_EXPIRED. A pairing dialog
left open on a screen overnight is not still a valid invitation in the morning.

**Approval is what mints the credential.** Before approval there is no secret,
so there is nothing for a hostile device to guess, capture or replay. The
credential is returned exactly once, to the device being paired, and never
again by any API.

**Both ends see the same code.** A six-digit verification code is shown on the
controller and on the joining device. Comparing them is what makes this a
pairing with *that* computer rather than with whatever answered first.
"""

from __future__ import annotations

import logging
import secrets
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

from agent.events import Event, bus
from distributed.identity import credentials
from distributed.models import (
    PAIRING_TTL_SECONDS,
    DeviceCapability,
    DeviceError,
    PairingRequest,
    PairingState,
    ResourceSummary,
    TrustState,
)
from distributed.registry import registry
from security.audit import AuditEvent, audit

log = logging.getLogger("nexus.distributed.pairing")

MAX_PENDING_REQUESTS = 20


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PairingBroker:
    """Outstanding pairing requests and the decisions made about them."""

    def __init__(self) -> None:
        self._requests: dict[str, PairingRequest] = {}
        self._lock = threading.Lock()

    # -- raising ----------------------------------------------------------

    async def request(
        self,
        *,
        device_id: str,
        name: str = "",
        platform: str = "",
        os_version: str = "",
        architecture: str = "",
        nexus_version: str = "",
        address: str = "",
        ttl: float = PAIRING_TTL_SECONDS,
    ) -> tuple[PairingRequest | None, str]:
        """A device asks to join. Creates a request; grants nothing."""
        device_id = (device_id or "").strip()
        if not device_id:
            return None, "a pairing request must name a device"

        existing = registry.get(device_id)
        if existing is not None and existing.trust_state is TrustState.BLOCKED:
            # A blocked device does not get to re-open the conversation by
            # asking again. Unblocking is a deliberate act by the user.
            audit.record(
                AuditEvent.DEVICE_PAIRING_REQUESTED,
                message=f"blocked device '{device_id}' attempted to pair",
                detail={"device_id": device_id, "refused": True},
            )
            return None, "this device is blocked"

        self.sweep()
        with self._lock:
            if len(self._requests) >= MAX_PENDING_REQUESTS:
                return None, "too many pairing requests are already waiting"

            # One live request per device. A device that asks twice replaces its
            # own request rather than filling the queue with identical prompts.
            for request_id, pending in list(self._requests.items()):
                if pending.device_id == device_id:
                    self._requests.pop(request_id, None)

            request = PairingRequest(
                device_id=device_id,
                name=name or device_id,
                platform=platform,
                os_version=os_version,
                architecture=architecture,
                nexus_version=nexus_version,
                address=address,
                verification_code=f"{secrets.randbelow(1_000_000):06d}",
                expires_at=(
                    _now() + timedelta(seconds=max(30.0, min(ttl, 3600.0)))
                ).isoformat(timespec="milliseconds"),
            )
            self._requests[request.request_id] = request

        audit.record(
            AuditEvent.DEVICE_PAIRING_REQUESTED,
            message=f"'{request.name}' asked to pair",
            detail={
                "device_id": device_id,
                "platform": platform,
                "address": address,
                "request_id": request.request_id,
            },
        )
        await bus.emit(
            Event.DEVICE_TRUST_REQUESTED,
            message=f"{request.name} wants to pair",
            device_id=device_id,
            request_id=request.request_id,
            verification_code=request.verification_code,
            platform=platform,
            address=address,
        )
        return request, ""

    # -- deciding ----------------------------------------------------------

    async def approve(
        self,
        request_id: str,
        *,
        capabilities: list[DeviceCapability] | None = None,
        resources: ResourceSummary | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """The user approved this device.

        Registers it, mints its credential and establishes trust — the whole of
        step 6's flow, in one user decision, because splitting it would leave a
        paired-but-unusable device the user has to remember to finish.

        Returns the credential **once**. The caller hands it to the joining
        device over the same channel the code was verified on, and it is never
        recoverable afterwards.
        """
        request = self.get(request_id)
        if request is None:
            return None, "no such pairing request"
        if request.expired:
            request.state = PairingState.EXPIRED
            return None, DeviceError.PAIRING_EXPIRED.value
        if request.state is not PairingState.AWAITING_APPROVAL:
            return None, f"this request is already {request.state.value}"

        device, error = await registry.register(
            device_id=request.device_id,
            name=request.name,
            platform=request.platform,
            os_version=request.os_version,
            architecture=request.architecture,
            nexus_version=request.nexus_version,
            address=request.address,
            capabilities=capabilities,
            resources=resources,
        )
        if device is None:
            return None, error or "the device could not be registered"

        try:
            secret = credentials.mint(request.device_id)
        except OSError:
            return None, "the credential could not be stored; pairing did not complete"

        request.credential_fingerprint = credentials.fingerprint(request.device_id)
        request.state = PairingState.COMPLETED

        trusted, message = await registry.trust(request.device_id)
        if not trusted:
            # The credential exists but trust did not take. Leave the device
            # PENDING rather than reporting success: it is visible, it is
            # authenticated, and it executes nothing until this is resolved.
            log.warning("paired %s but could not trust it: %s", request.device_id, message)

        with self._lock:
            self._requests.pop(request_id, None)

        return (
            {
                "device_id": request.device_id,
                "device": device.to_dict(),
                # The one and only time this leaves the process.
                "credential": secret,
                "credential_fingerprint": request.credential_fingerprint,
                "trusted": trusted,
                "protocol_version": _protocol_version(),
            },
            "",
        )

    async def deny(self, request_id: str) -> tuple[bool, str]:
        request = self.get(request_id)
        if request is None:
            return False, "no such pairing request"

        request.state = PairingState.DENIED
        with self._lock:
            self._requests.pop(request_id, None)

        audit.record(
            AuditEvent.DEVICE_PAIRING_REQUESTED,
            message=f"pairing with '{request.name}' was denied",
            detail={"device_id": request.device_id, "denied": True},
        )
        return True, "denied"

    # -- the joining side --------------------------------------------------

    def adopt(self, controller_device_id: str, credential: str) -> tuple[bool, str]:
        """Store the credential a controller minted for us.

        Called on the device that is joining, with the payload `approve`
        returned. The controller's device id is the key: this secret
        authenticates messages between exactly this pair.
        """
        if not credentials.adopt(controller_device_id, credential):
            return False, "the credential was not usable"
        return True, "paired"

    # -- inspection --------------------------------------------------------

    def get(self, request_id: str) -> PairingRequest | None:
        return self._requests.get((request_id or "").strip())

    def pending(self) -> list[PairingRequest]:
        self.sweep()
        return sorted(self._requests.values(), key=lambda r: r.created_at)

    def sweep(self) -> int:
        """Drop expired requests. Returns how many went."""
        with self._lock:
            expired = [rid for rid, r in self._requests.items() if r.expired]
            for request_id in expired:
                request = self._requests.pop(request_id, None)
                if request is not None:
                    request.state = PairingState.EXPIRED
                    log.info(
                        "pairing request from %s expired unapproved", request.device_id
                    )
        return len(expired)

    def clear(self) -> None:
        with self._lock:
            self._requests.clear()


def _protocol_version() -> str:
    from distributed.protocol import PROTOCOL_VERSION

    return PROTOCOL_VERSION


broker = PairingBroker()
