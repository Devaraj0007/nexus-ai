"""The kernel policy gate (section 7).

    PLAN -> RISK -> POLICY -> PERMISSION -> EXECUTION

Nothing reaches a provider without passing through `gate()`. That is the whole
job, and it is worth being precise about what it does and does not add.

It does **not** add a second policy engine. `security.policy_engine` is still
the only thing that decides whether an action is allowed; this module calls it,
in the state machine's `POLICY_CHECK` state, and records the answer on the
execution. The engine is deliberately consulted twice for a local tool -- once
here as a pre-flight, and once inside `agent.executor` at the moment of
execution -- because the two answers are about different instants and the
desktop moves in between. A pre-flight that passed is not a licence; the
executor still refuses.

It does **not** prompt. The kernel's job at this stage is to *know* that a
prompt will be needed, so it can enter `WAITING_FOR_PERMISSION`, emit
`KERNEL_PERMISSION_REQUIRED`, and let the UI show it. The single prompt itself
is raised by whichever layer owns the action -- `agent.executor` for a tool,
`skills.runner` for a skill, `distributed.dispatch` for a remote task -- so a
user is never asked the same question twice for one action.

What it does add is the refusal that has no owner anywhere else: a capability
that did not resolve, and a provider a plan has no business reaching.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.config import settings
from kernel.models import (
    CapabilityResolution,
    KernelError,
    KernelPlanStep,
    Provider,
)
from security.audit import AuditEvent, audit
from security.policy_engine import PolicyDecision, policy_engine
from security.risk_classifier import RiskLevel

log = logging.getLogger("nexus.kernel.policy")


@dataclass
class GateDecision:
    """The gate's answer for one step."""

    allowed: bool
    requires_permission: bool = False
    risk: RiskLevel = RiskLevel.SAFE
    reason: str = ""
    error_code: KernelError | None = None
    warnings: list[str] = field(default_factory=list)
    #: The underlying engine decision, when a local tool was evaluated.
    decision: PolicyDecision | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "requires_permission": self.requires_permission,
            "risk": int(self.risk),
            "risk_label": self.risk.label,
            "reason": self.reason,
            "error_code": self.error_code.value if self.error_code else None,
            "warnings": self.warnings,
        }


def _blocked(reason: str, code: KernelError, risk: RiskLevel = RiskLevel.HIGH_RISK) -> GateDecision:
    return GateDecision(allowed=False, risk=risk, reason=reason, error_code=code)


def gate(
    step: KernelPlanStep,
    resolution: CapabilityResolution,
    *,
    execution_id: str,
) -> GateDecision:
    """Evaluate one step. Never raises; a refusal is a decision."""
    # 1. A capability that did not resolve never reaches a provider. This is
    #    the check that makes "unknown capability -> BLOCK" true regardless of
    #    which provider the step claimed.
    if resolution.provider is None or not resolution.available:
        decision = _blocked(
            resolution.reason or f"'{step.capability}' could not be resolved",
            resolution.error_code or KernelError.CAPABILITY_UNAVAILABLE,
        )
        _audit(execution_id, step, decision)
        return decision

    if resolution.provider in {Provider.LOCAL_TOOL, Provider.DESKTOP_ACTION}:
        decision = _gate_tool(step, resolution, execution_id=execution_id)
    elif resolution.provider is Provider.REMOTE_TOOL:
        decision = _gate_remote(step, resolution, execution_id=execution_id)
    elif resolution.provider is Provider.SKILL:
        decision = _gate_skill(step, resolution)
    elif resolution.provider is Provider.WORKFLOW:
        decision = _gate_workflow(step, resolution)
    else:  # pragma: no cover - Provider is closed; a new member must be gated
        decision = _blocked(
            f"provider '{resolution.provider}' has no policy gate",
            KernelError.UNSUPPORTED,
        )

    _audit(execution_id, step, decision)
    return decision


def _gate_tool(
    step: KernelPlanStep, resolution: CapabilityResolution, *, execution_id: str
) -> GateDecision:
    decision = policy_engine.evaluate(
        resolution.handle, step.parameters, task_id=execution_id
    )
    if not decision.allowed:
        return GateDecision(
            allowed=False,
            risk=decision.risk_level,
            reason=decision.reason,
            error_code=KernelError.POLICY_BLOCKED,
            warnings=decision.warnings,
            decision=decision,
        )
    return GateDecision(
        allowed=True,
        requires_permission=decision.requires_permission,
        risk=decision.risk_level,
        reason=decision.reason,
        warnings=decision.warnings,
        decision=decision,
    )


def _gate_remote(
    step: KernelPlanStep, resolution: CapabilityResolution, *, execution_id: str
) -> GateDecision:
    """A remote step is gated twice over: here, against this machine's policy,
    and again by the target device before it runs anything.

    Evaluating it locally first is not redundant. The controller must not send
    an action its own policy would refuse -- otherwise "run it over there"
    becomes a way around the rules on this computer.
    """
    if not settings.distributed_enabled:
        return _blocked(
            "multi-computer execution is disabled on this machine",
            KernelError.CAPABILITY_UNAVAILABLE,
        )

    local = policy_engine.evaluate(resolution.handle, step.parameters, task_id=execution_id)
    if not local.allowed:
        return GateDecision(
            allowed=False,
            risk=local.risk_level,
            reason=f"refused locally before dispatch: {local.reason}",
            error_code=KernelError.POLICY_BLOCKED,
            decision=local,
        )

    from distributed.registry import registry as device_registry

    device = device_registry.get(resolution.target)
    if device is None or not device.trust_state.may_execute:
        return _blocked(
            f"device '{resolution.target}' is not trusted to execute tasks",
            KernelError.DEVICE_UNTRUSTED,
        )

    # A remote action always tells the user, whatever its risk: crossing a
    # machine boundary is itself the thing being consented to (phase 14).
    return GateDecision(
        allowed=True,
        requires_permission=True,
        risk=max(local.risk_level, RiskLevel.MODERATE),
        reason=f"remote execution on '{device.name}' requires confirmation",
        decision=local,
    )


def _gate_skill(step: KernelPlanStep, resolution: CapabilityResolution) -> GateDecision:
    """A skill is gated on its declared permissions and its trust.

    Its *tool calls* are gated individually by `skills.context`, which routes
    every one through the same policy engine. The kernel does not re-derive
    that; it refuses a skill that should not start at all.
    """
    from skills.models import SkillStatus, SkillTrust
    from skills.registry import registry as skill_registry

    record = skill_registry.get(resolution.handle)
    if record is None:
        return _blocked(
            f"no skill '{resolution.handle}' is installed", KernelError.CAPABILITY_UNAVAILABLE
        )
    if record.trust is SkillTrust.BLOCKED:
        return _blocked(f"skill '{record.skill_id}' is blocked", KernelError.POLICY_BLOCKED)
    if record.status is not SkillStatus.ENABLED:
        return _blocked(
            f"skill '{record.skill_id}' is {record.status.value}, not enabled",
            KernelError.POLICY_BLOCKED,
        )

    held = {g.permission for g in record.granted}
    missing = [p.value for p in record.declared_permissions if p not in held]
    if missing:
        return _blocked(
            "skill permissions not granted: " + ", ".join(missing),
            KernelError.PERMISSION_DENIED,
        )

    risk = RiskLevel.MODERATE
    if record.trust is SkillTrust.UNKNOWN:
        risk = RiskLevel.SENSITIVE
    return GateDecision(
        allowed=True,
        requires_permission=risk >= policy_engine.confirm_threshold(),
        risk=risk,
        reason=f"skill '{record.skill_id}' is enabled with every declared permission granted",
    )


def _gate_workflow(step: KernelPlanStep, resolution: CapabilityResolution) -> GateDecision:
    from workflows.store import workflows as workflow_store

    workflow = workflow_store.load(resolution.handle)
    if workflow is None:
        return _blocked(
            f"no workflow '{resolution.handle}' is stored", KernelError.CAPABILITY_UNAVAILABLE
        )
    unapproved = [p.value for p in workflow.unapproved_permissions]
    if unapproved:
        return _blocked(
            "workflow permissions not granted: " + ", ".join(unapproved),
            KernelError.PERMISSION_DENIED,
        )

    # `workflows.models.RiskLevel` is the workflow layer's own four-tier scale;
    # `numeric` is its integer, which lines up with the security ladder.
    try:
        risk = RiskLevel(min(3, max(0, int(workflow.risk.numeric))))
    except (TypeError, ValueError):
        risk = RiskLevel.MODERATE

    return GateDecision(
        allowed=True,
        requires_permission=risk >= policy_engine.confirm_threshold(),
        risk=risk,
        reason=f"workflow '{workflow.name}' has every permission it declares",
    )


def preflight(
    steps: list[KernelPlanStep],
    resolutions: list[CapabilityResolution],
    *,
    execution_id: str,
) -> tuple[bool, list[GateDecision], str]:
    """Gate a whole plan before the first action runs.

    A plan whose third step will certainly be refused should not have its first
    two run: half a plan leaves the desktop in a state nobody asked for.
    """
    decisions: list[GateDecision] = []
    if not steps:
        return False, [], "the plan contains no steps"

    for index, (step, resolution) in enumerate(zip(steps, resolutions), start=1):
        decision = gate(step, resolution, execution_id=execution_id)
        decisions.append(decision)
        if not decision.allowed and not step.optional:
            return False, decisions, f"step {index} ({step.capability}): {decision.reason}"
    return True, decisions, ""


def _audit(execution_id: str, step: KernelPlanStep, decision: GateDecision) -> None:
    audit.record(
        AuditEvent.SECURITY_CHECK_PASSED if decision.allowed else AuditEvent.SECURITY_CHECK_BLOCKED,
        task_id=execution_id,
        message=f"kernel gate: {decision.reason}"[:300],
        detail={
            "capability": step.capability,
            "step_id": step.id,
            "risk": int(decision.risk),
            "requires_permission": decision.requires_permission,
            "error_code": decision.error_code.value if decision.error_code else None,
        },
    )
