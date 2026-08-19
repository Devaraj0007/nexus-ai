"""A two-device harness for the phase 14 tests.

What it is, stated plainly so no test reads as claiming more than it proves:

Both devices run **in one process**, connected by `LoopbackTransport`. That is
not a mock. Every message still goes through the real envelope, the real HMAC
signature, the real replay guard, the real worker, and the worker's own
independent authorisation against the policy engine and the registries. What it
does *not* exercise is TLS and a physical network, which are `HttpsTransport`'s
job and are tested separately by `assert_secure`.

So: the protocol, the authentication, the authorisation and the execution path
are the production ones. The wire is not. That distinction is the honest limit
of an automated test on a single machine, and it is why the transport module
keeps the insecure-address refusal in code rather than in a comment.
"""

from __future__ import annotations

from dataclasses import dataclass

from distributed.capabilities import discover, discover_resources
from distributed.identity import credentials, local
from distributed.models import Heartbeat, TrustState
from distributed.registry import registry
from distributed.transport import transports
from distributed.worker import DeviceWorker

WORKER_DEVICE_ID = "device_b"
THIRD_DEVICE_ID = "device_c"


@dataclass
class Fleet:
    """The controller (this machine) and one or more worker devices."""

    controller_id: str
    workers: dict[str, DeviceWorker]

    def worker(self, device_id: str = WORKER_DEVICE_ID) -> DeviceWorker:
        return self.workers[device_id]


async def add_device(
    device_id: str,
    *,
    name: str = "",
    trusted: bool = True,
    online: bool = True,
) -> DeviceWorker:
    """Register, pair and wire one worker device."""
    resources = discover_resources()
    await registry.register(
        device_id=device_id,
        name=name or device_id,
        platform="windows",
        architecture="x64",
        nexus_version="1.4.0",
        address="https://" + device_id + ".local:8443",
        capabilities=discover(resources),
        resources=resources,
    )
    # Capabilities are set explicitly: `register` refreshes a description but
    # deliberately does not overwrite capabilities on re-registration.
    await registry.set_capabilities(device_id, discover(resources), resources)

    credentials.mint(device_id)
    if trusted:
        await registry.trust(device_id)
    if online:
        await registry.heartbeat(Heartbeat(device_id=device_id))

    worker = DeviceWorker(device_id=device_id)
    transports.register_loopback(device_id, worker.handle)
    return worker


async def build_fleet(*device_ids: str) -> Fleet:
    """This machine as the controller, plus the named trusted worker devices."""
    resources = discover_resources()
    await registry.register(
        device_id=local.device_id,
        name=local.name,
        platform="windows",
        is_local=True,
        capabilities=discover(resources),
        resources=resources,
    )
    await registry.set_capabilities(local.device_id, discover(resources), resources)

    controller = registry.get(local.device_id)
    assert controller is not None and controller.trust_state is TrustState.TRUSTED

    from distributed.worker import worker as local_worker

    transports.register_loopback(local.device_id, local_worker.handle)
    # The controller needs a credential to sign as itself when it is also the
    # target of a task — the local device is reached through the same
    # authenticated path as any other.
    if not credentials.has(local.device_id):
        credentials.mint(local.device_id)

    workers = {}
    for device_id in (device_ids or (WORKER_DEVICE_ID,)):
        workers[device_id] = await add_device(device_id)
    return Fleet(controller_id=local.device_id, workers=workers)
