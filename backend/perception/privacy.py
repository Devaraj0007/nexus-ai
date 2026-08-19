"""What perceived data may leave this machine (phase 16, step 16.10).

Perception is the layer that produces the most sensitive data Nexus ever holds:
a screenshot of this desktop may contain anything that was on it, a microphone
recording is the operator's voice, a document is whatever the operator opened.
`intelligence.routing.may_leave_device` already owns the local-first decision;
this module is the perception-shaped face of it, so no perception module has to
re-derive which class of data it is holding.

The screen is device-only under that policy, and that has a concrete
consequence worth stating plainly: **screen pixels are never sent to a remote
vision model.** Screen understanding is answered locally from the accessibility
tree and local OCR. A remote model may be asked about an image or a document
the operator explicitly handed over — that is a different act with a different
consent — and even then only with a granted permission.

Nothing here decides whether an *action* is allowed; that remains
`security.policy_engine`. This decides only whether bytes may cross the network.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

from intelligence.routing import DataClass, may_leave_device

log = logging.getLogger("nexus.perception.privacy")


class PerceptionSource(str, Enum):
    """Where perceived bytes came from. Decides their data class."""

    SCREEN = "screen"
    IMAGE_FILE = "image_file"
    DOCUMENT_FILE = "document_file"
    MICROPHONE = "microphone"
    #: Content the user pasted or typed themselves.
    USER_SUPPLIED = "user_supplied"


_DATA_CLASS: dict[PerceptionSource, DataClass] = {
    PerceptionSource.SCREEN: DataClass.SCREEN,
    PerceptionSource.IMAGE_FILE: DataClass.FILESYSTEM,
    PerceptionSource.DOCUMENT_FILE: DataClass.FILESYSTEM,
    # A recording of the operator speaking is input, in the same sense as
    # keystrokes: it is what the human did at this machine.
    PerceptionSource.MICROPHONE: DataClass.INPUT,
    PerceptionSource.USER_SUPPLIED: DataClass.USER_REQUEST,
}


@dataclass(frozen=True)
class EgressDecision:
    allowed: bool
    reason: str
    source: PerceptionSource
    data_class: DataClass
    #: True when a permission grant would change the answer, False when the
    #: local-first policy refuses outright and no prompt can override it.
    permission_would_help: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "source": self.source.value,
            "data_class": self.data_class.value,
            "permission_would_help": self.permission_would_help,
        }


def data_class_for(source: PerceptionSource) -> DataClass:
    return _DATA_CLASS[source]


def may_send(source: PerceptionSource) -> EgressDecision:
    """Whether bytes from `source` may be sent to a remote provider.

    A denial here is final for the local-first classes. For a file the operator
    named, egress is *policy-permitted* but still requires the caller to hold a
    permission grant — `permission_would_help` says which of the two it is.
    """
    data_class = data_class_for(source)
    allowed, reason = may_leave_device(data_class)
    if not allowed:
        return EgressDecision(
            allowed=False,
            reason=reason,
            source=source,
            data_class=data_class,
            permission_would_help=False,
        )
    return EgressDecision(
        allowed=True,
        reason=f"{data_class.value} may leave the device with the operator's approval",
        source=source,
        data_class=data_class,
        permission_would_help=True,
    )


def local_only(source: PerceptionSource) -> bool:
    """True when this source can only ever be perceived on this machine."""
    return not may_send(source).allowed
