"""Failure classification and recovery integration (section 10).

    FAILURE -> CLASSIFY -> SAFE RETRY? -> ALTERNATIVE APPROVED STRATEGY?
            -> RETRY / RECOVER -> VERIFY -> CONTINUE or FAIL

The recovery *engine* is `agent.recovery`, which already exists and already
refuses to route around a security block. This module adds the two decisions
the kernel has to make before it is allowed to ask that engine anything.

**Some failures must not be recovered from.** A policy block, a denied
permission and an untrusted device are answers, not obstacles. Retrying them is
how a coordinator turns into a bypass, so they classify as terminal here and
never reach the engine.

**A retry is not free.** "Safe retry" means: doing this again, having possibly
already done it once, is harmless. A read is. A delete is not, and neither is
anything the registry marks destructive or the classifier rates SENSITIVE or
above -- an action whose first attempt may have half-succeeded is retried only
where repeating it cannot compound the damage. That is what "do not retry
dangerous side effects blindly" means concretely.

No learning. The alternative strategies considered are the ones the existing
engine proposes, filtered to registered capabilities. Nothing here records what
worked or prefers it next time; that is a later phase.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from kernel.models import (
    ActionResult,
    ActionStatus,
    CapabilityResolution,
    KernelError,
    KernelPlanStep,
    Provider,
    VerificationState,
)
from security.risk_classifier import RiskLevel

log = logging.getLogger("nexus.kernel.recovery")


class FailureClass(str, Enum):
    POLICY_BLOCKED = "policy_blocked"
    PERMISSION_DENIED = "permission_denied"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"
    DEVICE_UNREACHABLE = "device_unreachable"
    TIMEOUT = "timeout"
    VERIFICATION_FAILED = "verification_failed"
    TOOL_ERROR = "tool_error"
    CANCELLED = "cancelled"
    LIMIT_EXCEEDED = "limit_exceeded"

    @property
    def terminal(self) -> bool:
        """Failures the kernel must not attempt to work around."""
        return self in {
            FailureClass.POLICY_BLOCKED,
            FailureClass.PERMISSION_DENIED,
            FailureClass.CANCELLED,
            FailureClass.LIMIT_EXCEEDED,
        }


@dataclass
class RecoveryDecision:
    """What the kernel will do about one failed step."""

    recover: bool
    failure: FailureClass
    reason: str = ""
    #: Steps to run in place of the failed one. Empty means "retry it as-is".
    steps: list[KernelPlanStep] = field(default_factory=list)
    retry_same: bool = False
    question: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "recover": self.recover,
            "failure": self.failure.value,
            "reason": self.reason,
            "retry_same": self.retry_same,
            "steps": [s.to_dict() for s in self.steps],
            "question": self.question,
        }


def classify(result: ActionResult, verification: VerificationState) -> FailureClass:
    """Name the failure. Reads what happened, never what was intended."""
    if result.status is ActionStatus.CANCELLED:
        return FailureClass.CANCELLED
    if result.policy_blocked or result.error_code is KernelError.POLICY_BLOCKED:
        return FailureClass.POLICY_BLOCKED
    if result.permission_denied or result.error_code is KernelError.PERMISSION_DENIED:
        return FailureClass.PERMISSION_DENIED
    if result.error_code is KernelError.CAPABILITY_UNAVAILABLE:
        return FailureClass.CAPABILITY_UNAVAILABLE
    if result.error_code is KernelError.DEVICE_UNREACHABLE:
        return FailureClass.DEVICE_UNREACHABLE
    if result.error_code is KernelError.LIMIT_EXCEEDED:
        return FailureClass.LIMIT_EXCEEDED
    if result.status is ActionStatus.TIMEOUT or result.error_code is KernelError.RUNTIME_EXCEEDED:
        return FailureClass.TIMEOUT
    if verification is VerificationState.FAIL or result.error_code is KernelError.VERIFICATION_FAILED:
        return FailureClass.VERIFICATION_FAILED
    return FailureClass.TOOL_ERROR


def safe_to_retry(step: KernelPlanStep, resolution: CapabilityResolution) -> tuple[bool, str]:
    """Whether repeating this exact action cannot compound its side effects."""
    if step.risk >= RiskLevel.SENSITIVE:
        return False, f"'{step.capability}' is {step.risk.label} and is not retried automatically"

    if resolution.provider in {Provider.LOCAL_TOOL, Provider.DESKTOP_ACTION, Provider.REMOTE_TOOL}:
        from automation.registry import registry as tool_registry

        if tool_registry.has(resolution.handle):
            spec = tool_registry.get(resolution.handle)
            if spec.destructive:
                return False, f"'{spec.name}' is destructive and is never retried blindly"

    if resolution.provider is Provider.REMOTE_TOOL:
        # Phase 14's rule, kept: work that may already have run on another
        # computer is not re-sent on a guess.
        return False, "a remote action is not re-dispatched automatically"

    if resolution.provider is Provider.WORKFLOW:
        return False, "a workflow run is not restarted automatically"

    return True, ""


async def decide(
    *,
    execution_id: str,
    goal: str,
    step: KernelPlanStep,
    resolution: CapabilityResolution,
    result: ActionResult,
    verification: VerificationState,
    attempt: int,
    max_retries: int,
) -> RecoveryDecision:
    """Classify the failure and, where allowed, ask the recovery engine."""
    failure = classify(result, verification)

    if failure.terminal:
        return RecoveryDecision(
            recover=False,
            failure=failure,
            reason=result.error or f"{failure.value} is not something to work around",
        )

    if attempt >= max_retries:
        return RecoveryDecision(
            recover=False,
            failure=failure,
            reason=f"the retry limit of {max_retries} was reached",
        )

    retryable, why_not = safe_to_retry(step, resolution)

    # A capability that is not there will not be there on a second attempt.
    if failure is FailureClass.CAPABILITY_UNAVAILABLE:
        return RecoveryDecision(
            recover=False,
            failure=failure,
            reason=resolution.reason or "the capability is unavailable",
        )

    from agent.executor import StepOutcome
    from agent.recovery import recovery_engine
    from ai.schemas import PlanStep, RecoveryStrategy

    outcome = StepOutcome(
        success=False,
        result=result.output,
        error=result.error or "",
        policy_blocked=result.policy_blocked,
        permission_denied=result.permission_denied,
    )
    plan_step = PlanStep(
        tool=resolution.handle or step.capability,
        parameters=dict(step.parameters),
        description=step.description,
        expectation=step.verification,
    )

    try:
        proposal = await recovery_engine.handle(
            task_id=execution_id,
            goal=goal,
            step=plan_step,
            outcome=outcome,
            attempt=attempt,
        )
    except Exception as exc:  # noqa: BLE001 - a failed recovery is a failure, not a crash
        log.debug("recovery engine raised: %s", exc)
        return RecoveryDecision(
            recover=retryable,
            failure=failure,
            reason=why_not or "retrying the same action",
            retry_same=retryable,
        )

    if proposal.strategy is RecoveryStrategy.ABORT:
        return RecoveryDecision(recover=False, failure=failure, reason=proposal.diagnosis)
    if proposal.strategy is RecoveryStrategy.ASK_USER:
        return RecoveryDecision(
            recover=False,
            failure=failure,
            reason=proposal.diagnosis,
            question=proposal.question,
        )

    # Every proposed step is converted through the kernel planner, so an
    # alternative is subject to the same "must name a registered capability"
    # rule as an original plan -- and will be gated again before it runs.
    from kernel.planner import from_steps

    replacement, dropped = from_steps(goal, proposal.steps, source="recovery")
    if dropped:
        log.warning("recovery proposed unregistered capabilities: %s", sorted(set(dropped)))

    if proposal.strategy is RecoveryStrategy.RETRY or not replacement.steps:
        if not retryable:
            return RecoveryDecision(recover=False, failure=failure, reason=why_not)
        return RecoveryDecision(
            recover=True,
            failure=failure,
            reason=proposal.diagnosis or "retrying the same action",
            retry_same=True,
        )

    for index, candidate in enumerate(replacement.steps, start=1):
        candidate.id = f"{step.id}_r{attempt + 1}_{index}"

    return RecoveryDecision(
        recover=True,
        failure=failure,
        reason=proposal.diagnosis or f"recovering with {len(replacement.steps)} alternative step(s)",
        steps=replacement.steps,
    )
