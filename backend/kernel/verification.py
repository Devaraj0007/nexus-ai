"""The observation and verification loop (section 9).

    EXECUTE -> OBSERVE -> COMPARE EXPECTED STATE -> VERIFY

Verification is not re-implemented here. `automation.verifier` already checks a
tool's postcondition deterministically, and `agent.executor` already runs both
it and the model's reading of the result before it returns. What this module
does is decide, from that evidence, which of four states the kernel is in --
and, for the important actions, refuse to call an execution successful until it
is `PASS`.

The four states are not three plus a synonym:

    PASS      the expected state was observed
    FAIL      the expected state was observed to be absent
    UNKNOWN   nothing conclusive was observed
    TIMEOUT   the check itself ran out of time

`UNKNOWN` on a low-risk action is tolerated -- an execution is not failed for
being inconclusive about a screenshot. `UNKNOWN` on an action the plan marked
important is not: that is precisely the case where "it probably worked" is the
wrong answer.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from kernel.models import (
    ActionResult,
    ActionStatus,
    KernelPlanStep,
    Provider,
    VerificationState,
)
from security.risk_classifier import RiskLevel

log = logging.getLogger("nexus.kernel.verification")

#: How long a supplementary observation may take before it is a TIMEOUT.
OBSERVE_TIMEOUT_SECONDS = 10.0

#: Verdict vocabularies the subsystems use, mapped onto the kernel's four.
_VERDICTS: dict[str, VerificationState] = {
    "pass": VerificationState.PASS,
    "fail": VerificationState.FAIL,
    "uncertain": VerificationState.UNKNOWN,
    "unknown": VerificationState.UNKNOWN,
    "skipped": VerificationState.UNKNOWN,
    "timeout": VerificationState.TIMEOUT,
}

#: Actions at or above this risk are not "probably done". They are verified or
#: they are not successful.
IMPORTANT_RISK = RiskLevel.MODERATE


def important(step: KernelPlanStep, provider: Provider | None) -> bool:
    """Whether this action must be verified before it counts as successful."""
    if step.optional:
        return False
    if provider in {Provider.REMOTE_TOOL, Provider.WORKFLOW}:
        return True
    return step.risk >= IMPORTANT_RISK


def read(result: ActionResult) -> tuple[VerificationState, str]:
    """Map a provider's verification payload onto the kernel's four states."""
    if result.status is ActionStatus.TIMEOUT:
        return VerificationState.TIMEOUT, result.error or "the action timed out"
    if result.status in {ActionStatus.BLOCKED, ActionStatus.CANCELLED}:
        return VerificationState.UNKNOWN, result.error or "the action did not run"

    payload = result.verification or {}
    raw = str(payload.get("verdict") or payload.get("status") or "").strip().lower()
    state = _VERDICTS.get(raw, VerificationState.UNKNOWN)

    detail = str(
        payload.get("evidence") or payload.get("detail") or payload.get("reason") or ""
    )[:300]

    # A provider that reported nothing about verification, on an action that
    # failed outright, is FAIL rather than UNKNOWN: the failure is the evidence.
    if not raw and result.status is ActionStatus.FAILED:
        return VerificationState.FAIL, result.error or "the action failed"
    if not detail and state is VerificationState.UNKNOWN:
        detail = "no conclusive evidence was recorded"
    return state, detail


#: The verification method that means "this step is proved by the screen
#: moving". `kernel.capabilities` assigns it to every input-category tool --
#: a click, a keystroke, a typed string -- because those have no other
#: post-condition to check. Phase 16 is what finally implements it.
VISUAL_METHOD = "screen_changed"


def needs_visual(step: KernelPlanStep) -> bool:
    """Whether this step's verification is the screen changing."""
    return step.verification == VISUAL_METHOD


def corroborate(
    state: VerificationState,
    change: Any,
    *,
    detail: str = "",
) -> tuple[VerificationState, str]:
    """Fold a `perception.visual_state.VisualChange` into a verdict.

    This is the deterministic verification of an input action, and it is the
    one case where "nothing happened" is proof rather than absence of proof: a
    click that ran cleanly and moved nothing did not land on anything.

    It is deliberately asymmetric. NO_CHANGE can fail a step. A screen that
    moved can only *fail to contradict* one -- EXPECTED_CHANGE reaches PASS
    because the plan said what to look for and it appeared, while an
    unexplained repaint stays UNKNOWN, because "the screen is different" is not
    evidence that it is different in the way that was asked for.

    A verdict the provider already reached conclusively is never overridden:
    an executor that proved PASS or FAIL knows more than a pixel signature.
    """
    from perception.visual_state import ChangeClass

    if state in {VerificationState.PASS, VerificationState.FAIL}:
        return state, detail

    verdict = getattr(change, "verdict", None)
    if verdict is None or verdict is ChangeClass.UNKNOWN:
        return state, detail or "the screen could not be compared"

    if verdict is ChangeClass.NO_CHANGE:
        return (
            VerificationState.FAIL,
            f"nothing on screen changed: {getattr(change, 'detail', '')}".strip(": "),
        )
    if verdict is ChangeClass.EXPECTED_CHANGE:
        return (
            VerificationState.PASS,
            f"the screen changed as expected: {getattr(change, 'detail', '')}".strip(": "),
        )
    if verdict is ChangeClass.SIGNIFICANT_CHANGE:
        return (
            VerificationState.UNKNOWN,
            "most of the screen changed unexpectedly; "
            f"{getattr(change, 'detail', '')}".strip("; "),
        )
    return (
        VerificationState.UNKNOWN,
        f"the screen changed, but not measurably as expected: "
        f"{getattr(change, 'detail', '')}".strip(": "),
    )


async def observe(*, with_screenshot: bool = True) -> tuple[dict[str, Any], bool]:
    """Take a supplementary observation. Returns (payload, timed_out).

    Best-effort: the executor has usually observed already, and a failure to
    look again is not a failure of the action.
    """
    from automation.screen import observer

    try:
        observation = await asyncio.wait_for(
            observer.observe(with_screenshot=with_screenshot, with_ui_tree=True, with_ocr=False),
            timeout=OBSERVE_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        return {"error": "observation timed out"}, True
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - observation is never load-bearing
        log.debug("kernel observation failed: %s", exc)
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}, False
    return observation.to_dict(), False


def settle(
    step: KernelPlanStep,
    result: ActionResult,
    state: VerificationState,
) -> tuple[bool, str]:
    """Final word on one action: (counts_as_success, why_not).

    This is where "execution is not considered successful until verification
    succeeds" is actually enforced, and where it is deliberately *not* enforced
    for actions that do not warrant it.
    """
    if result.status is not ActionStatus.SUCCESS:
        return False, result.error or "the action did not succeed"

    if state is VerificationState.PASS:
        return True, ""
    if state is VerificationState.FAIL:
        return False, "verification failed: the expected state was not observed"

    if important(step, result.provider):
        if state is VerificationState.TIMEOUT:
            return False, "verification timed out on an action that requires proof"
        return False, "verification was inconclusive on an action that requires proof"

    # Low-risk and inconclusive: the tool said it worked and nothing contradicts
    # it. Recorded as UNKNOWN, not quietly upgraded to PASS.
    return True, ""


def aggregate(states: list[VerificationState]) -> VerificationState:
    """One verdict for a whole execution.

    Worst-first, not majority: one step that demonstrably did not happen makes
    the execution unverified, however many others did.
    """
    if not states:
        return VerificationState.UNKNOWN
    if VerificationState.FAIL in states:
        return VerificationState.FAIL
    if VerificationState.TIMEOUT in states:
        return VerificationState.TIMEOUT
    if all(s is VerificationState.PASS for s in states):
        return VerificationState.PASS
    return VerificationState.UNKNOWN
