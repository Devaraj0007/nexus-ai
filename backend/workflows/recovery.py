"""Failure classification and recovery for unattended runs (phase 12, step 20).

`agent.recovery` already exists and asks a model what to do about a failed step.
That is right for an interactive task, where a person is watching and a wrong
answer costs one retry. It is the wrong shape here for two reasons: a scheduled
run at 3am has nobody to catch a bad decision, and a recovery path that needs
`NVIDIA_API_KEY` would mean workflows silently stop recovering whenever the key
is missing or the endpoint is slow.

So workflow recovery is deterministic. The classification comes from the
executor's own flags and the error text, and each class maps to one action. It
is duller than a model and that is the point — a scheduled workflow should fail
the same way every time, so the failure can be understood and fixed.

The pipeline the spec asks for, in order:

    STEP FAILURE -> REOBSERVE -> CLASSIFY -> SAFE RETRY? -> ALTERNATIVE
                 -> VERIFY -> CONTINUE / PAUSE / FAIL

**A refusal is never recoverable.** A policy block or a denied permission maps
to ABORT, and no amount of retry budget changes that. This is the single most
important line in the module: an unattended workflow retrying against the
security layer is a machine grinding on a locked door all night.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

log = logging.getLogger("nexus.workflows.recovery")


class FailureClass(str, Enum):
    """Why a step failed, in the only terms that change what happens next."""

    #: The security layer said no. Never retried.
    REFUSED = "refused"
    #: The desktop changed under the action.
    HIJACKED = "hijacked"
    #: Nothing was there to act on — window, file or element missing.
    PRECONDITION_MISSING = "precondition_missing"
    #: Took too long. Often just a slow machine.
    TIMEOUT = "timeout"
    #: The tool itself reported a recoverable problem.
    TRANSIENT = "transient"
    #: The parameters were wrong. Retrying sends the same wrong ones.
    INVALID = "invalid"
    #: Could not be classified.
    UNKNOWN = "unknown"


class RecoveryAction(str, Enum):
    RETRY = "retry"
    #: Re-observe first, then retry — for a step that failed to find something.
    REOBSERVE_AND_RETRY = "reobserve_and_retry"
    #: Stop the run and wait for the user.
    PAUSE = "pause"
    #: End the run.
    ABORT = "abort"
    #: The step was optional; carry on without it.
    CONTINUE = "continue"


#: Error-text patterns per class. Checked after the structural flags, which are
#: authoritative — text matching is a fallback, never the first answer.
_PATTERNS: list[tuple[re.Pattern[str], FailureClass]] = [
    (re.compile(r"\b(not found|no such|does not exist|could not find|no window|"
                r"missing|unavailable)\b", re.I), FailureClass.PRECONDITION_MISSING),
    (re.compile(r"\b(timed? ?out|did not finish within|deadline)\b", re.I),
     FailureClass.TIMEOUT),
    (re.compile(r"\b(invalid parameters?|validation|rejected by|bad request|"
                r"must be|is not a valid)\b", re.I), FailureClass.INVALID),
    (re.compile(r"\b(transient|temporar\w*|busy|locked|in use|retry|connection reset|"
                r"try again)\b", re.I), FailureClass.TRANSIENT),
]

#: Classes for which trying the identical action again can plausibly work.
#:
#: UNKNOWN is in here, which deserves justifying. The alternative — refusing to
#: retry anything we could not name — sounds safer and is not: it means a step
#: whose author explicitly set `max_attempts=3` gets one attempt because the
#: error text was unfamiliar. The budget is the author's decision and the
#: default is 1, so retrying an unknown failure only ever happens because
#: someone opted in. The genuinely unsafe classes (REFUSED, HIJACKED, INVALID)
#: are excluded before this set is consulted and no budget overrides them.
_SAFE_TO_RETRY = frozenset(
    {
        FailureClass.TIMEOUT,
        FailureClass.TRANSIENT,
        FailureClass.PRECONDITION_MISSING,
        FailureClass.UNKNOWN,
    }
)


@dataclass
class Diagnosis:
    failure_class: FailureClass
    action: RecoveryAction
    reason: str
    #: True only when the same action may be attempted again.
    retryable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_class": self.failure_class.value,
            "action": self.action.value,
            "reason": self.reason,
            "retryable": self.retryable,
        }


def classify(
    *,
    error: str,
    policy_blocked: bool = False,
    permission_denied: bool = False,
    hijacked: bool = False,
) -> FailureClass:
    """What kind of failure this was.

    The structural flags win over the text. An executor that set
    `policy_blocked` has already made the decision; re-deriving it from an error
    message that happens to contain the word "timeout" would be a way to talk
    ourselves out of a refusal.
    """
    if policy_blocked or permission_denied:
        return FailureClass.REFUSED
    if hijacked:
        return FailureClass.HIJACKED

    text = error or ""
    for pattern, failure_class in _PATTERNS:
        if pattern.search(text):
            return failure_class
    return FailureClass.UNKNOWN


def diagnose(
    *,
    error: str,
    attempt: int,
    max_attempts: int,
    optional: bool = False,
    policy_blocked: bool = False,
    permission_denied: bool = False,
    hijacked: bool = False,
) -> Diagnosis:
    """Classify a failure and decide what the engine should do about it."""
    failure_class = classify(
        error=error,
        policy_blocked=policy_blocked,
        permission_denied=permission_denied,
        hijacked=hijacked,
    )

    if failure_class is FailureClass.REFUSED:
        return Diagnosis(
            failure_class=failure_class,
            action=RecoveryAction.ABORT,
            reason=(
                "the security layer refused this step; a workflow must not retry a refusal "
                "unattended"
            ),
            retryable=False,
        )

    if failure_class is FailureClass.HIJACKED:
        return Diagnosis(
            failure_class=failure_class,
            action=RecoveryAction.PAUSE,
            reason=(
                "the desktop changed while the step was running, so the next action would "
                "land somewhere unintended"
            ),
            retryable=False,
        )

    if failure_class is FailureClass.INVALID:
        return Diagnosis(
            failure_class=failure_class,
            action=RecoveryAction.CONTINUE if optional else RecoveryAction.ABORT,
            reason="the parameters were rejected; retrying would send the same ones",
            retryable=False,
        )

    budget_left = attempt < max(1, max_attempts)

    if failure_class in _SAFE_TO_RETRY and budget_left:
        action = (
            RecoveryAction.REOBSERVE_AND_RETRY
            if failure_class is FailureClass.PRECONDITION_MISSING
            else RecoveryAction.RETRY
        )
        return Diagnosis(
            failure_class=failure_class,
            action=action,
            reason=f"{failure_class.value} on attempt {attempt} of {max_attempts}",
            retryable=True,
        )

    if optional:
        return Diagnosis(
            failure_class=failure_class,
            action=RecoveryAction.CONTINUE,
            reason="the step is optional, so the run continues without it",
            retryable=False,
        )

    return Diagnosis(
        failure_class=failure_class,
        action=RecoveryAction.ABORT,
        reason=(
            f"{failure_class.value} and the retry budget is spent"
            if not budget_left
            else f"{failure_class.value} is not safe to retry automatically"
        ),
        retryable=False,
    )


async def reobserve() -> str:
    """Drop the cached world state and take a fresh look.

    Returns a short description of what is there now. Reuses the Phase 7 world
    model rather than observing directly, so the reobservation the recovery path
    sees is the same one the next condition check will see — two different
    snapshots would make "it is not there" and "it is there" both true.
    """
    try:
        from agent.world_state import world

        world.invalidate("workflow step failed")
        state = await world.snapshot()
        if state.error:
            return f"re-observed with errors: {state.error[:120]}"
        return (
            f"{len(state.open_windows)} window(s) open; "
            f"active: {state.active_application or 'nothing'}"
        )
    except Exception as exc:  # noqa: BLE001 - reobservation is best-effort
        log.debug("could not re-observe: %s", exc)
        return f"could not re-observe the desktop: {str(exc)[:120]}"
