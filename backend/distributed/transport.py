"""Secure transport between Nexus instances (phase 14, step 17).

Two implementations behind one interface.

``LoopbackTransport``
    Delivers a message to a worker in this process. Nothing touches a network,
    so there is nothing to encrypt — the honest statement is that confidentiality
    is provided by the process boundary, not by TLS. Used for this machine's own
    device entry and as the harness the two-device tests drive, where it
    exercises the *entire* real path: signing, replay checking, authentication,
    the worker's independent authorisation, and result verification.

``HttpsTransport``
    Real remote execution. TLS for confidentiality and integrity on the wire,
    HMAC for authentication of the peer. Both, not either: TLS proves you are
    talking to a host with a certificate, the signature proves the message came
    from the device you paired with, and remote execution needs the second one.

The insecure-transport rule is enforced in code rather than documented:
`resolve` refuses a non-HTTPS address outright in production mode. In test mode
a loopback `http://127.0.0.1` address is permitted so a developer can run two
instances on one machine, and it is *logged as insecure every time* rather than
being silently normal.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

from app.config import settings
from distributed.models import DeviceError
from distributed.protocol import Message, ProtocolError

log = logging.getLogger("nexus.distributed.transport")

DEFAULT_TIMEOUT = 30.0

#: Where a Nexus device receives messages from a controller.
MESSAGE_PATH = "/api/devices/messages"


class TransportError(Exception):
    """The message could not be delivered, or the reply could not be read."""

    def __init__(self, message: str, *, code: DeviceError = DeviceError.TRANSPORT_FAILED) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class Transport(ABC):
    """One channel to one device."""

    #: False means "this channel does not itself provide confidentiality".
    encrypted: bool = False
    name: str = "transport"

    @abstractmethod
    async def send(self, message: Message, *, timeout: float = DEFAULT_TIMEOUT) -> Message:
        """Deliver a message and return the peer's reply."""

    async def close(self) -> None:  # pragma: no cover - nothing to close by default
        return None


class LoopbackTransport(Transport):
    """In-process delivery to a worker.

    The handler is injected rather than imported, so this module has no
    dependency on the worker and the tests can stand up a second, independent
    worker instance representing "the other computer".
    """

    encrypted = False
    name = "loopback"

    def __init__(
        self, handler: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
    ) -> None:
        self._handler = handler

    async def send(self, message: Message, *, timeout: float = DEFAULT_TIMEOUT) -> Message:
        try:
            raw = await asyncio.wait_for(self._handler(message.to_dict()), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise TransportError(
                f"the device did not answer within {timeout:.0f}s", code=DeviceError.TIMEOUT
            ) from exc
        except ProtocolError:
            raise
        except Exception as exc:  # noqa: BLE001 - a worker crash is a transport failure here
            raise TransportError(f"the device failed to answer: {exc}"[:200]) from exc

        if not isinstance(raw, dict):
            raise TransportError("the device returned an unreadable reply")
        return Message.from_dict(raw)


class HttpsTransport(Transport):
    """TLS-authenticated delivery to a remote Nexus."""

    encrypted = True
    name = "https"

    def __init__(self, address: str, *, verify: bool = True) -> None:
        self.address = address.rstrip("/")
        self._verify = verify
        self._client: Any = None

    async def _ensure_client(self) -> Any:
        if self._client is None:
            import httpx

            from app import version

            self._client = httpx.AsyncClient(
                base_url=self.address,
                verify=self._verify,
                timeout=DEFAULT_TIMEOUT,
                headers={"User-Agent": version.user_agent()},
            )
        return self._client

    async def send(self, message: Message, *, timeout: float = DEFAULT_TIMEOUT) -> Message:
        client = await self._ensure_client()
        try:
            response = await client.post(
                MESSAGE_PATH, json=message.to_dict(), timeout=timeout
            )
        except Exception as exc:  # noqa: BLE001 - httpx raises a family of these
            raise TransportError(
                f"could not reach {self.address}: {type(exc).__name__}"[:200]
            ) from exc

        if response.status_code >= 400:
            raise TransportError(
                f"{self.address} answered {response.status_code}",
                code=(
                    DeviceError.AUTHENTICATION_FAILED
                    if response.status_code in {401, 403}
                    else DeviceError.TRANSPORT_FAILED
                ),
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise TransportError("the device returned a non-JSON reply") from exc
        return Message.from_dict(payload)

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            finally:
                self._client = None


def assert_secure(address: str) -> None:
    """Refuse an address that cannot carry remote execution safely (step 17).

    HTTPS or WSS, or nothing. The single exception is a loopback address while
    Nexus is in test mode, which is how two instances are run on one developer
    machine — and it is logged as insecure every time so it never becomes the
    quiet default.
    """
    parsed = urlparse((address or "").strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()

    if scheme in {"https", "wss"}:
        return

    is_loopback = host in {"127.0.0.1", "localhost", "::1"}
    if scheme in {"http", "ws"} and is_loopback and settings.is_test_mode:
        log.warning(
            "device address %s is not encrypted; permitted only because Nexus is in "
            "test mode and the address is loopback",
            address,
        )
        return

    raise TransportError(
        f"'{address}' is not a secure address; remote execution needs https or wss",
        code=DeviceError.TRANSPORT_INSECURE,
    )


class TransportRegistry:
    """Which channel reaches which device."""

    def __init__(self) -> None:
        self._loopback: dict[str, LoopbackTransport] = {}
        self._remote: dict[str, HttpsTransport] = {}

    def register_loopback(
        self, device_id: str, handler: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
    ) -> None:
        """Route this device's messages to an in-process worker."""
        self._loopback[device_id] = LoopbackTransport(handler)

    def unregister(self, device_id: str) -> None:
        self._loopback.pop(device_id, None)
        self._remote.pop(device_id, None)

    def resolve(self, device: Any) -> Transport:
        """The channel for `device`, or a refusal explaining why there is none."""
        device_id = getattr(device, "device_id", "")

        loopback = self._loopback.get(device_id)
        if loopback is not None:
            return loopback

        address = getattr(device, "address", "") or ""
        if not address:
            raise TransportError(
                f"'{getattr(device, 'name', device_id)}' has no address to reach it on"
            )

        assert_secure(address)

        existing = self._remote.get(device_id)
        if existing is not None and existing.address == address.rstrip("/"):
            return existing

        transport = HttpsTransport(address)
        self._remote[device_id] = transport
        return transport

    async def close(self) -> None:
        for transport in list(self._remote.values()):
            await transport.close()
        self._remote.clear()

    def clear(self) -> None:
        self._loopback.clear()
        self._remote.clear()


transports = TransportRegistry()
