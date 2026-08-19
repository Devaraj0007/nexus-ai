"""The policy engine — zero-trust gate between the AI's plan and the OS.

Every proposed action passes through `evaluate()`. The AI's opinion about
whether something is safe is never consulted; only the registry's declared risk
floor, the runtime mode, and the classifier's parameter inspection matter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.config import SecurityLevel, settings
from automation.registry import ToolError, ToolNotFound, ToolSpec, registry
from security.audit import AuditEvent, audit
from security.risk_classifier import (
    RiskLevel,
    classify,
    contains_forbidden_command,
    is_protected_path,
)

#: Which risk level starts requiring a human answer, per security level.
_CONFIRM_THRESHOLD: dict[SecurityLevel, RiskLevel] = {
    SecurityLevel.PARANOID: RiskLevel.MODERATE,
    SecurityLevel.BALANCED: RiskLevel.SENSITIVE,
    SecurityLevel.PERMISSIVE: RiskLevel.HIGH_RISK,
}

#: Parameter names treated as filesystem locations.
_PATH_KEYS = ("path", "source", "destination", "directory", "target")


class PolicyViolation(Exception):
    def __init__(self, reason: str, *, risk_level: RiskLevel = RiskLevel.HIGH_RISK) -> None:
        super().__init__(reason)
        self.reason = reason
        self.risk_level = risk_level


@dataclass
class PolicyDecision:
    allowed: bool
    tool: str
    risk_level: RiskLevel
    requires_permission: bool = False
    reason: str = ""
    validated: BaseModel | None = None
    spec: ToolSpec | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "tool": self.tool,
            "risk_level": int(self.risk_level),
            "risk_label": self.risk_level.label,
            "requires_permission": self.requires_permission,
            "reason": self.reason,
            "warnings": self.warnings,
        }


class PolicyEngine:
    """Stateless evaluator. Safe to call concurrently."""

    def confirm_threshold(self) -> RiskLevel:
        return _CONFIRM_THRESHOLD[settings.security_level]

    # -- filesystem ----------------------------------------------------
    def _check_path(self, raw: str, *, writing: bool) -> tuple[bool, str]:
        """Validate a filesystem location against protected + workspace rules."""
        if not raw or not str(raw).strip():
            return False, "empty path"

        text = str(raw)
        # Reject traversal before resolution so the intent is visible in logs.
        if ".." in Path(text).parts:
            return False, "path traversal ('..') is not permitted"

        try:
            # Resolved through the filesystem layer's own helper so the policy
            # engine and the tool agree on what a path means. Resolving it
            # differently here blocked "documents/report.md" — which the tools
            # accept — as though it pointed at the backend's working directory.
            from automation.filesystem import resolve_workspace_path

            resolved = resolve_workspace_path(text).resolve()
        except (OSError, ValueError, RuntimeError) as exc:
            return False, f"path could not be resolved: {exc}"

        if is_protected_path(resolved):
            return False, f"'{resolved}' is a protected system or credential location"

        if not writing:
            return True, ""

        roots = settings.workspace_roots
        for root in roots:
            try:
                resolved.relative_to(root)
            except ValueError:
                continue
            return True, ""

        allowed = ", ".join(str(r) for r in roots)
        return False, (
            f"'{resolved}' is outside the approved workspace. Allowed roots: {allowed}"
        )

    # -- main entry point ----------------------------------------------
    def evaluate(
        self,
        tool_name: str,
        parameters: dict[str, Any] | None,
        *,
        task_id: str | None = None,
    ) -> PolicyDecision:
        parameters = dict(parameters or {})
        warnings: list[str] = []

        # 1. Tool must exist in the registry.
        try:
            spec = registry.get(tool_name)
        except ToolNotFound:
            decision = PolicyDecision(
                allowed=False,
                tool=tool_name,
                risk_level=RiskLevel.HIGH_RISK,
                reason=f"'{tool_name}' is not a registered tool",
            )
            self._log(decision, task_id, parameters)
            return decision

        # 2. Schema validation (typed, rejects unexpected shapes).
        try:
            validated = spec.parse(parameters)
        except ToolError as exc:
            decision = PolicyDecision(
                allowed=False,
                tool=tool_name,
                risk_level=spec.permission_level,
                reason=str(exc),
                spec=spec,
            )
            self._log(decision, task_id, parameters)
            return decision

        clean_params = validated.model_dump()

        # 3. Test-mode restrictions.
        if settings.is_test_mode:
            if spec.blocked_in_test_mode:
                decision = PolicyDecision(
                    allowed=False,
                    tool=tool_name,
                    risk_level=spec.permission_level,
                    reason=f"'{tool_name}' is disabled in test mode",
                    spec=spec,
                )
                self._log(decision, task_id, clean_params)
                return decision
            if spec.destructive:
                decision = PolicyDecision(
                    allowed=False,
                    tool=tool_name,
                    risk_level=max(spec.permission_level, RiskLevel.SENSITIVE),
                    reason=f"destructive tool '{tool_name}' is blocked in test mode",
                    spec=spec,
                )
                self._log(decision, task_id, clean_params)
                return decision

        # 4. Risk classification from the real parameter values.
        risk = classify(tool_name, clean_params, spec.permission_level)

        # 5. Filesystem and command-shaped parameter checks.
        writing = spec.destructive or spec.permission_level >= RiskLevel.MODERATE
        for key in _PATH_KEYS:
            value = clean_params.get(key)
            if not isinstance(value, str) or not value:
                continue
            ok, why = self._check_path(value, writing=writing)
            if not ok:
                decision = PolicyDecision(
                    allowed=False,
                    tool=tool_name,
                    risk_level=RiskLevel.HIGH_RISK,
                    reason=why,
                    spec=spec,
                )
                self._log(decision, task_id, clean_params)
                return decision

        for key, value in clean_params.items():
            if isinstance(value, str):
                offender = contains_forbidden_command(value)
                if offender:
                    decision = PolicyDecision(
                        allowed=False,
                        tool=tool_name,
                        risk_level=RiskLevel.HIGH_RISK,
                        reason=(
                            f"parameter '{key}' contains a forbidden operation "
                            f"('{offender}')"
                        ),
                        spec=spec,
                    )
                    self._log(decision, task_id, clean_params)
                    return decision

        # 6. Nothing above LEVEL 3 may ever run automatically.
        requires_permission = risk >= self.confirm_threshold()

        if risk >= RiskLevel.HIGH_RISK:
            warnings.append(
                "high-risk action: Nexus will not elevate privileges or bypass UAC"
            )

        if spec.external and settings.is_test_mode:
            decision = PolicyDecision(
                allowed=False,
                tool=tool_name,
                risk_level=risk,
                reason=f"'{tool_name}' reaches the network, which is blocked in test mode",
                spec=spec,
            )
            self._log(decision, task_id, clean_params)
            return decision

        decision = PolicyDecision(
            allowed=True,
            tool=tool_name,
            risk_level=risk,
            requires_permission=requires_permission,
            reason=(
                f"{risk.label}; confirmation required"
                if requires_permission
                else f"{risk.label}; auto-approved"
            ),
            validated=validated,
            spec=spec,
            warnings=warnings,
        )
        self._log(decision, task_id, clean_params)
        return decision

    def validate_plan(
        self, steps: list[dict[str, Any]], *, task_id: str | None = None
    ) -> tuple[bool, list[PolicyDecision], str]:
        """Pre-flight an entire plan. Returns (ok, decisions, reason)."""
        decisions: list[PolicyDecision] = []
        if not steps:
            return False, [], "plan contains no steps"
        if len(steps) > settings.max_steps:
            return (
                False,
                [],
                f"plan has {len(steps)} steps, exceeding the limit of {settings.max_steps}",
            )

        for index, step in enumerate(steps, start=1):
            tool = step.get("tool", "")
            decision = self.evaluate(tool, step.get("parameters"), task_id=task_id)
            decisions.append(decision)
            if not decision.allowed:
                return False, decisions, f"step {index} ({tool}): {decision.reason}"
        return True, decisions, ""

    def _log(
        self, decision: PolicyDecision, task_id: str | None, parameters: dict[str, Any]
    ) -> None:
        audit.record(
            AuditEvent.SECURITY_CHECK_PASSED if decision.allowed else AuditEvent.SECURITY_CHECK_BLOCKED,
            task_id=task_id,
            message=decision.reason,
            detail={
                "tool": decision.tool,
                "risk": int(decision.risk_level),
                "requires_permission": decision.requires_permission,
                "parameters": parameters,
            },
        )


policy_engine = PolicyEngine()
