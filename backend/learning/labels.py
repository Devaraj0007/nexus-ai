"""What a training row is labelled with (phase 17, steps 17.1 and 17.4).

Three labels come out of one telemetry row:

    success        did the task finish successfully
    failure mode   if not, what kind of failure was it
    strategy       which approach was taken, so ranking can compare them

The failure taxonomy is the spec's list, plus the two the kernel already
distinguishes and a model must never confuse with a failure: a policy block and
a denied permission are *answers*, not defects, and a model trained to predict
them as failures would learn to route around the security layer. They are
labelled, kept out of the failure-prediction training set by
`TRAINABLE_MODES`, and that exclusion is asserted by the tests.

Historical rows predate the kernel recording an error code, so `derive` infers
what it honestly can from what those rows do carry and returns `UNKNOWN` for
the rest. `UNKNOWN` is not a class a model is trained to predict; it is the
label that means "this row cannot teach anything about failure modes", and such
rows are dropped from that model's dataset rather than being quietly folded
into a plausible bucket.
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class FailureMode(str, Enum):
    NONE = "none"
    TIMEOUT = "timeout"
    TARGET_MISMATCH = "target_mismatch"
    APPLICATION_FAILURE = "application_failure"
    VERIFICATION_FAILURE = "verification_failure"
    PERMISSION_DENIED = "permission_denied"
    POLICY_BLOCKED = "policy_blocked"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    CANCELLED = "cancelled"
    PLANNING_FAILURE = "planning_failure"
    #: Not derivable from this row. Never predicted, never trained on.
    UNKNOWN = "unknown"


#: Kernel error codes mapped onto the taxonomy.
_FROM_ERROR_CODE: dict[str, FailureMode] = {
    "RUNTIME_EXCEEDED": FailureMode.TIMEOUT,
    "LIMIT_EXCEEDED": FailureMode.RESOURCE_EXHAUSTION,
    "VERIFICATION_FAILED": FailureMode.VERIFICATION_FAILURE,
    "CAPABILITY_UNAVAILABLE": FailureMode.APPLICATION_FAILURE,
    "DEVICE_UNREACHABLE": FailureMode.APPLICATION_FAILURE,
    "DEVICE_UNTRUSTED": FailureMode.POLICY_BLOCKED,
    "EXECUTION_FAILED": FailureMode.APPLICATION_FAILURE,
    "PLANNING_FAILED": FailureMode.PLANNING_FAILURE,
    "INTENT_REFUSED": FailureMode.POLICY_BLOCKED,
    "POLICY_BLOCKED": FailureMode.POLICY_BLOCKED,
    "PERMISSION_DENIED": FailureMode.PERMISSION_DENIED,
    "CANCELLED": FailureMode.CANCELLED,
    "UNSUPPORTED": FailureMode.APPLICATION_FAILURE,
    "PAUSE_UNSUPPORTED": FailureMode.APPLICATION_FAILURE,
}

#: The modes a failure model may be trained to predict. A refusal and a
#: cancellation are decisions, not defects: predicting them as failures would
#: teach the ranker to avoid the security layer, which is the one thing ML must
#: never learn to do.
TRAINABLE_MODES: tuple[FailureMode, ...] = (
    FailureMode.TIMEOUT,
    FailureMode.TARGET_MISMATCH,
    FailureMode.APPLICATION_FAILURE,
    FailureMode.VERIFICATION_FAILURE,
    FailureMode.RESOURCE_EXHAUSTION,
)

#: Modes that describe a decision rather than a defect.
DECISION_MODES: frozenset[FailureMode] = frozenset(
    {FailureMode.POLICY_BLOCKED, FailureMode.PERMISSION_DENIED, FailureMode.CANCELLED}
)


def from_error_code(code: str | None) -> FailureMode:
    """The mode a kernel error code names."""
    if not code:
        return FailureMode.UNKNOWN
    return _FROM_ERROR_CODE.get(str(code).upper(), FailureMode.UNKNOWN)


def derive(row: dict[str, Any]) -> FailureMode:
    """The failure mode of one telemetry row, or UNKNOWN.

    Reads the recorded error code when there is one. Older rows have none, so
    the fallback uses only signals that mean one thing: a verification verdict
    of `fail` is a verification failure, and a run that stopped at its runtime
    ceiling is a timeout. Everything else stays UNKNOWN — a guess here would
    become a training label, and a wrong training label is worse than a
    missing one.
    """
    if row.get("success"):
        return FailureMode.NONE

    recorded = str(row.get("failure_mode") or "").strip().lower()
    if recorded:
        try:
            return FailureMode(recorded)
        except ValueError:
            pass

    mode = from_error_code(row.get("error_code"))
    if mode is not FailureMode.UNKNOWN:
        return mode

    if str(row.get("verification", "")).lower() == "fail":
        return FailureMode.VERIFICATION_FAILURE

    return FailureMode.UNKNOWN


def trainable(mode: FailureMode) -> bool:
    return mode in TRAINABLE_MODES
