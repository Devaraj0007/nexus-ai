"""A two-device harness for the Phase 14 tests.

Not named `test_*` so pytest does not collect it as a suite.

What this is, stated plainly so the tests are not read as claiming more than
they prove: **two Nexus device identities inside one process**, connected by the
`LoopbackTransport`. It is not two physical computers, and it does not exercise
TLS, real network loss, or two independent policy configurations.

What it *does* exercise is everything above the socket, unmocked:

* real HMAC signing and verification with per-device credentials,
* the real replay guard,
* the real `DeviceWorker`, including its independent re-authorisation,
* the real `agent.executor`, policy engine, permission broker and verifier,
* the real `Dispatcher`, with its trust, capability, conflict and approval gates.

The worker on the "other" device is a genuinely separate `DeviceWorker`
instance with its own identity and its own credential, and the controller
reaches it only by signing a message and handing it to a transport. There is no
path in these tests that calls the executor directly on the other device's
behalf, which is the property that makes the result meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import app.config as config_module
from distributed.capabilities import discover, discover_resources
from distributed.identity import CredentialStore, credentials, local
from distributed.models import DeviceStatus, Heartbeat
from distributed.worker import DeviceWorker


@dataclass
class Fleet:
    """Two or more device identities and the wiring between them."""

    controller_id: str
    workers: dict[str, DeviceWorker] = field(default_factory=dict)
    #: Each simulated device's own credential store, keyed by device id. Real
    #: separate directories, because two computers do not share a key file.
    stores: dict[str, Any] = field(default_factory=dict)
    #: Device ids whose transport is currently "unplugged".
    disconnected: set[str] = field(default_factory=set)

    def worker(self, device_id: str) -> DeviceWorker:
        return self.workers[device_id]

    def disconnect(self, device_id: str) -> None:
        """Simulate the device going away, without changing its trust."""
        self.disconnected.add(device_id)

    def reconnect(self, device_id: str) -> None:
        self.disconnected.discard(device_id)


async def build_fleet(tmp_path, monkeypatch, *, extra_devices: tuple[str, ...] = ("device-b",)):
    """Stand up a controller plus one or more trusted worker devices."""
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    local.reset_cache()

    from distributed.dispatch import dispatcher
    from distributed.observability import metrics
    from distributed.pairing import broker
    from distributed.protocol import guard
    from distributed.registry import registry
    from distributed.transport import TransportError, transports
    from distributed.worker import worker as local_worker

    registry.clear()
    broker.clear()
    dispatcher.clear()
    transports.clear()
    guard.forget_all()
    metrics.clear()

    resources = discover_resources()
    capabilities = discover(resources)

    controller_id = local.device_id
    await registry.register(
        device_id=controller_id,
        name="Controller",
        platform="windows",
        is_local=True,
        capabilities=capabilities,
        resources=resources,
    )
    transports.register_loopback(controller_id, local_worker.handle)

    fleet = Fleet(controller_id=controller_id)

    for device_id in extra_devices:
        await registry.register(
            device_id=device_id,
            name=device_id.replace("-", " ").title(),
            platform="windows",
            address="https://" + device_id + ".local:8443",
            capabilities=capabilities,
            resources=resources,
        )
        # The real pairing exchange, without the dialog: the controller mints a
        # secret filed under the joining device's id, and the joining device
        # adopts the same bytes filed under the controller's id. Both halves,
        # in two separate stores — anything less would be testing a shortcut.
        secret = credentials.mint(device_id)
        device_store = CredentialStore(root=tmp_path / "machines" / device_id)
        assert device_store.adopt(controller_id, secret)

        await registry.trust(device_id)
        await registry.heartbeat(
            Heartbeat(device_id=device_id, status=DeviceStatus.ONLINE, resources=resources)
        )

        device_worker = DeviceWorker(device_id=device_id, store=device_store)
        fleet.workers[device_id] = device_worker
        fleet.stores[device_id] = device_store

        def make_handler(worker_ref: DeviceWorker, this_id: str):
            async def handler(raw: dict[str, Any]) -> dict[str, Any]:
                if this_id in fleet.disconnected:
                    # What a dead link looks like from the controller's side.
                    raise TransportError(f"{this_id} is unreachable")
                return await worker_ref.handle(raw)

            return handler

        transports.register_loopback(device_id, make_handler(device_worker, device_id))

    return fleet


def teardown_fleet() -> None:
    from distributed.dispatch import dispatcher
    from distributed.observability import metrics
    from distributed.pairing import broker
    from distributed.protocol import guard
    from distributed.registry import registry
    from distributed.transport import transports

    registry.clear()
    broker.clear()
    dispatcher.clear()
    transports.clear()
    guard.forget_all()
    metrics.clear()
    local.reset_cache()


def auto_approve(monkeypatch, *, approve: bool = True) -> list[dict[str, Any]]:
    """Answer every permission prompt, recording what was asked.

    Returns the list of prompts so a test can assert on what the user was
    actually shown — which for a remote action is the point of step 20.
    """
    from security.permissions import permission_broker

    asked: list[dict[str, Any]] = []

    async def fake_request(**kwargs: Any) -> bool:
        asked.append(kwargs)
        return approve

    monkeypatch.setattr(permission_broker, "request", fake_request)
    return asked
