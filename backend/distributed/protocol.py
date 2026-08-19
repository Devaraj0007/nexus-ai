"""The controller/device message protocol (phase 14, steps 18, 37.8).

One envelope shape for every message in both directions, and a replay window
that both ends enforce. The envelope is deliberately boring: `message_id`,
`device_id`, `timestamp`, `type`, `payload`, `protocol_version` — exactly what
the spec asks for — plus a `nonce` and a `signature` that `identity` computes.

Two properties are worth stating because they are the ones a reader will want
to check rather than take on faith:

**Replay is refused, not deduplicated silently.** A repeated `message_id`
returns REPLAY_DETECTED. Dropping it quietly would make a replayed
`TASK_REQUEST` look to the sender exactly like a lost one, and the sender's
natural response to a lost request is to send it again.

**The signature covers the timestamp and the nonce.** Signing only the payload
would leave a captured message replayable forever with a rewritten clock.

The seen-message cache is bounded in both size and time. It is in memory: a
process restart widens the replay window back to `REPLAY_WINDOW_SECONDS`, which
is the honest limit of a design with no shared clock and no persistent counter,
and is why the window is minutes rather than hours.
"""

from __future__ import annotations

import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

#: Bumped when the envelope or the semantics of a message type change. A peer
#: on a different major version is refused rather than guessed at.
PROTOCOL_VERSION = "1.0"

#: How far a message's timestamp may be from ours before it is refused. Covers
#: ordinary clock skew between two personal computers, not much more.
REPLAY_WINDOW_SECONDS = 120.0

#: Ceiling on remembered message ids. Older entries fall out by time first.
MAX_SEEN_MESSAGES = 20_000


class MessageType(str, Enum):
    """The closed set of things one Nexus may say to another (step 18)."""

    TASK_REQUEST = "TASK_REQUEST"
    TASK_ACCEPTED = "TASK_ACCEPTED"
    TASK_REJECTED = "TASK_REJECTED"
    TASK_STARTED = "TASK_STARTED"
    TASK_PROGRESS = "TASK_PROGRESS"
    TASK_WAITING = "TASK_WAITING"
    TASK_RESULT = "TASK_RESULT"
    TASK_FAILED = "TASK_FAILED"
    TASK_CANCELLED = "TASK_CANCELLED"
    TASK_HEARTBEAT = "TASK_HEARTBEAT"
    CAPABILITY_UPDATE = "CAPABILITY_UPDATE"
    DEVICE_STATUS = "DEVICE_STATUS"
    # Control messages. Cancel and pause are requests like any other and go
    # through the same authentication and replay checks as a task.
    CANCEL_REQUEST = "CANCEL_REQUEST"
    PAUSE_REQUEST = "PAUSE_REQUEST"
    RESUME_REQUEST = "RESUME_REQUEST"
    PAIRING_REQUEST = "PAIRING_REQUEST"
    PAIRING_RESULT = "PAIRING_RESULT"


class ProtocolError(Exception):
    """A message that cannot be trusted enough to act on."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class Message:
    """One envelope. Every field the spec lists, plus replay defence."""

    type: MessageType
    device_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    message_id: str = field(default_factory=lambda: f"msg_{uuid.uuid4().hex}")
    timestamp: str = field(default_factory=_now_iso)
    protocol_version: str = PROTOCOL_VERSION
    #: Random per message. Makes two otherwise identical messages distinct
    #: without the sender needing a counter it would have to persist.
    nonce: str = field(default_factory=lambda: secrets.token_hex(12))
    #: Filled by `identity.sign_message`. Not part of the signed body.
    signature: str = ""
    #: Correlates a reply with its request. Not signed-over separately; it is
    #: inside the body like everything else.
    correlation_id: str = ""

    def signing_body(self) -> dict[str, Any]:
        """Exactly what the signature covers.

        Everything except the signature itself — including the timestamp and
        the nonce, so a captured message cannot be re-dated.
        """
        return {
            "message_id": self.message_id,
            "device_id": self.device_id,
            "timestamp": self.timestamp,
            "type": self.type.value,
            "payload": self.payload,
            "protocol_version": self.protocol_version,
            "nonce": self.nonce,
            "correlation_id": self.correlation_id,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.signing_body(), "signature": self.signature}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        data = data or {}
        try:
            kind = MessageType(str(data.get("type", "")))
        except ValueError as exc:
            raise ProtocolError(
                "PROTOCOL_MISMATCH", f"unknown message type '{data.get('type')}'"
            ) from exc

        return cls(
            type=kind,
            device_id=str(data.get("device_id", "")),
            payload=dict(data.get("payload") or {}),
            message_id=str(data.get("message_id", "")),
            timestamp=str(data.get("timestamp", "")),
            protocol_version=str(data.get("protocol_version", "")),
            nonce=str(data.get("nonce", "")),
            signature=str(data.get("signature", "")),
            correlation_id=str(data.get("correlation_id", "")),
        )

    def reply(self, kind: MessageType, device_id: str, **payload: Any) -> "Message":
        """A response correlated to this message."""
        return Message(
            type=kind,
            device_id=device_id,
            payload=dict(payload),
            correlation_id=self.message_id,
        )


def compatible(version: str) -> bool:
    """Whether we speak a peer's protocol version.

    Same major version only. A minor difference is additive by convention; a
    major difference means a field this code reads may mean something else.
    """
    ours = PROTOCOL_VERSION.split(".")[0]
    try:
        theirs = str(version).split(".")[0]
    except (AttributeError, IndexError):
        return False
    return bool(theirs) and theirs == ours


class ReplayGuard:
    """Remembers message ids inside the freshness window (step 37.8)."""

    def __init__(self, window: float = REPLAY_WINDOW_SECONDS) -> None:
        self._window = window
        self._seen: dict[str, float] = {}
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        if len(self._seen) < MAX_SEEN_MESSAGES // 2:
            # Cheap path: only walk the dict when it is worth walking.
            stale = [k for k, t in self._seen.items() if now - t > self._window]
        else:
            stale = [k for k, t in self._seen.items() if now - t > self._window]
            if len(self._seen) - len(stale) > MAX_SEEN_MESSAGES:
                # Still over the ceiling after pruning by age: drop the oldest.
                ordered = sorted(self._seen.items(), key=lambda kv: kv[1])
                stale.extend(k for k, _ in ordered[: len(self._seen) - MAX_SEEN_MESSAGES])
        for key in stale:
            self._seen.pop(key, None)

    def check(self, message: Message) -> tuple[bool, str]:
        """Whether this message is fresh and unseen. Records it if so."""
        if not message.message_id:
            return False, "the message carries no id"

        now = time.time()
        stamped = _epoch(message.timestamp)
        if not stamped:
            return False, "the message carries no readable timestamp"
        if abs(now - stamped) > self._window:
            return False, (
                f"the message is {abs(now - stamped):.0f}s out of date "
                f"(window is {self._window:.0f}s)"
            )

        with self._lock:
            self._prune(now)
            if message.message_id in self._seen:
                return False, "this message has already been processed"
            self._seen[message.message_id] = now
        return True, ""

    def forget_all(self) -> None:
        with self._lock:
            self._seen.clear()

    @property
    def size(self) -> int:
        return len(self._seen)


def _epoch(value: str) -> float:
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return 0.0


#: One guard per process. Both the worker (inbound requests) and the dispatcher
#: (inbound results) consult it, which is correct: a replayed *result* is as
#: dangerous as a replayed request, because it would settle a task that is still
#: running.
guard = ReplayGuard()
