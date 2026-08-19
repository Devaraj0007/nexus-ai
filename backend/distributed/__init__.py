"""Distributed intelligence (phase 14).

Nexus was a single-computer platform. This package extends it to a set of
trusted computers without duplicating any of the machinery that made the single
computer safe: the tool registry, the policy engine, the permission broker, the
verifier, the workflow engine, the skill runner and the event bus are all reused
exactly as they are. What is new here is *who* runs a step and how that
instruction is proved to be legitimate on the way over.

The load-bearing claim of the whole package is one sentence:

    **the target device is the authority on what happens to the target device.**

A controller can *ask*. It cannot grant itself trust, capability or permission
on hardware it does not own. So every check the controller runs before
dispatching — trust, capability, permission, policy — is run *again* by the
worker on the receiving side against its own local state, and the worker's
answer is the one that decides. A compromised controller therefore gains no more
on the target than the target's own user already allowed.

Module map:

``models``          Device, RemoteTask, capabilities, trust, statuses
``protocol``        the message envelope, protocol version, replay prevention
``identity``        per-device credentials and message authentication
``store``           persistence, integrity-stamped, alongside the other stores
``registry``        the one authoritative device registry
``pairing``         the user-approved, expiring pairing flow
``capabilities``    what this machine can do, and what a task needs
``permissions``     controller + device + skill + workflow, ANDed
``transport``       authenticated, encrypted channels (and in-process loopback)
``worker``          the receiving side: re-checks everything, then executes
``dispatch``        the sending side: validate, dispatch, observe, verify
``observability``   latencies and availability, with no payloads in them
``manager``         wiring, heartbeat monitoring, startup and shutdown
"""

from __future__ import annotations

__all__ = ["models", "protocol", "identity", "registry", "dispatch", "manager"]
