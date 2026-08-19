"""Kernel planning: intent in, structured plan out (sections 5, 17).

The kernel does not talk to a model directly. It asks `ai.planner`, which is
the project's existing provider abstraction over NVIDIA, and then converts what
comes back into `KernelPlan` -- a shape whose every step names a registered
capability and carries no executable text.

Two properties this module is responsible for, and they are the reason it
exists rather than the kernel calling `ai.planner` inline:

**Only structured decisions enter the kernel.** `TaskPlan.reasoning` and
`Intent.reasoning` are the model's own narration. They are not copied into the
plan, the context, the timeline, the events or the result. What crosses this
boundary is the goal, the steps and the tool names.

**A plan that names something unregistered is not a plan.** Unknown capabilities
are dropped here and reported, before capability resolution and long before the
policy gate, so a hallucinated tool never becomes a step that something later
has to refuse.
"""

from __future__ import annotations

import logging
from typing import Any

from ai.schemas import Intent, IntentKind, PlanStep, TaskPlan
from automation.registry import registry as tool_registry
from kernel.capabilities import canonical, verification_for
from kernel.models import ExecutionKind, KernelPlan, KernelPlanStep
from security.risk_classifier import RiskLevel, classify

log = logging.getLogger("nexus.kernel.planner")


class KernelPlanningError(Exception):
    """No usable plan could be produced. Carries a user-facing reason."""


def _risk_for(tool: str, parameters: dict[str, Any]) -> RiskLevel:
    """The step's risk floor, escalated by its actual parameters.

    Read from the registry and the classifier, never from the model. A plan
    that labels a step "LOW" does not make it low.
    """
    if not tool_registry.has(tool):
        return RiskLevel.HIGH_RISK
    spec = tool_registry.get(tool)
    try:
        return classify(tool, parameters, spec.permission_level)
    except Exception:  # noqa: BLE001 - an unclassifiable step is not a safe one
        return max(spec.permission_level, RiskLevel.SENSITIVE)


def _target_for(tool: str, parameters: dict[str, Any]) -> str:
    for key in ("name", "application", "title_contains", "url", "query", "path"):
        value = parameters.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:120]
    return ""


def from_steps(
    goal: str,
    steps: list[PlanStep],
    *,
    source: str = "ai",
    expected_outcome: str = "",
) -> tuple[KernelPlan, list[str]]:
    """Convert AI plan steps into a kernel plan. Returns (plan, dropped)."""
    converted: list[KernelPlanStep] = []
    dropped: list[str] = []

    for index, step in enumerate(steps, start=1):
        tool = canonical(step.tool)
        if not tool_registry.has(tool):
            dropped.append(step.tool)
            continue
        parameters = dict(step.parameters or {})
        converted.append(
            KernelPlanStep(
                id=f"step_{index}",
                capability=tool,
                parameters=parameters,
                target=_target_for(tool, parameters),
                description=step.description or tool,
                risk=_risk_for(tool, parameters),
                verification=verification_for(tool),
                optional=bool(step.optional),
            )
        )

    plan = KernelPlan(
        goal=goal[:400],
        steps=converted,
        source=source,
        expected_outcome=expected_outcome[:300],
    )
    return plan, dropped


def explicit_plan(
    *,
    kind: ExecutionKind,
    goal: str,
    capability: str,
    parameters: dict[str, Any] | None = None,
    target: str = "",
) -> KernelPlan:
    """A one-step plan for a caller who named exactly what they want.

    A named tool, skill or workflow still becomes a plan and still travels the
    whole pipeline. The alternative -- a shortcut for "the caller was specific"
    -- would be a second execution path that skips capability resolution and
    the policy gate, which is the thing this phase exists to remove.
    """
    parameters = dict(parameters or {})
    tool = canonical(capability)
    risk = _risk_for(tool, parameters) if tool_registry.has(tool) else RiskLevel.MODERATE
    return KernelPlan(
        goal=goal[:400] or capability,
        source="explicit",
        expected_outcome="",
        steps=[
            KernelPlanStep(
                id="step_1",
                capability=capability,
                parameters=parameters,
                target=target,
                description=goal[:200] or capability,
                risk=risk,
                verification=verification_for(tool),
            )
        ],
    )


class KernelPlanner:
    """Turns a request into a `KernelPlan` using the configured AI provider."""

    async def understand(self, request: str, *, context: str = "") -> Intent:
        """Classify the request. Falls back to a deterministic intent when no
        provider is configured, rather than refusing to run at all."""
        from ai.planner import get_planner

        planner = get_planner()
        plan, intent = planner.fast_path(request)
        if intent is not None:
            return intent

        from ai.nvidia_client import AIUnavailable

        try:
            return await planner.understand(request)
        except AIUnavailable:
            # No key configured. A deterministic intent keeps the pipeline
            # honest: planning will fail with PLANNING_FAILED rather than the
            # kernel inventing a plan.
            return Intent(
                kind=IntentKind.COMPLEX_TASK,
                goal=request[:200],
                confidence=0.0,
                reasoning="",
            )

    async def build(
        self,
        request: str,
        *,
        intent: Intent | None = None,
        context: str = "",
        max_steps: int = 25,
    ) -> KernelPlan:
        """Produce a structured plan. Raises `KernelPlanningError` on refusal."""
        from ai.nvidia_client import AIResponseError, AIUnavailable
        from ai.planner import PlanningError, get_planner
        from security.input_sanitizer import sanitise_user_input

        planner = get_planner()
        sanitised = sanitise_user_input(request)

        fast_plan, fast_intent = planner.fast_path(sanitised.text)
        if fast_plan is not None:
            plan, dropped = from_steps(
                fast_intent.goal if fast_intent else sanitised.text,
                fast_plan.steps,
                source="fastpath",
                expected_outcome=fast_plan.expected_outcome,
            )
            if plan.steps:
                return _truncate(plan, max_steps)
            log.debug("fast-path plan dropped every step: %s", dropped)

        if intent is not None and intent.kind is IntentKind.REFUSE:
            raise KernelPlanningError(
                "This request was classified as unsafe to perform."
            )

        try:
            task_plan: TaskPlan
            task_plan, resolved_intent = await planner.plan(sanitised, context=context)
        except (PlanningError, AIResponseError) as exc:
            raise KernelPlanningError(str(exc)) from exc
        except AIUnavailable as exc:
            raise KernelPlanningError(
                "No AI provider is configured, so this request cannot be planned."
            ) from exc

        if resolved_intent.kind is IntentKind.REFUSE:
            raise KernelPlanningError(
                "This request was classified as unsafe to perform."
            )

        plan, dropped = from_steps(
            resolved_intent.goal or task_plan.task or sanitised.text,
            task_plan.steps,
            source=task_plan.source or "ai",
            expected_outcome=task_plan.expected_outcome,
        )
        if dropped:
            log.warning("planner named unregistered capabilities: %s", sorted(set(dropped)))
        if not plan.steps:
            raise KernelPlanningError(
                "The plan named no registered capability that Nexus can perform."
            )
        return _truncate(plan, max_steps)


def _truncate(plan: KernelPlan, max_steps: int) -> KernelPlan:
    """Trim to the step budget. A plan over budget is cut here rather than
    discovered halfway through, so the user sees the whole shape up front."""
    if len(plan.steps) <= max_steps:
        return plan
    plan.steps = plan.steps[:max_steps]
    plan.expected_outcome = (
        plan.expected_outcome or ""
    ) + f" (trimmed to the {max_steps}-step limit)"
    return plan


def intent_to_dict(intent: Intent) -> dict[str, Any]:
    """The structured half of an intent. `reasoning` is deliberately absent --
    it is the model's narration, and section 17 keeps it out of the kernel."""
    return {
        "kind": intent.kind.value,
        "goal": intent.goal,
        "entities": intent.entities,
        "requires_browser": intent.requires_browser,
        "requires_screen": intent.requires_screen,
        "confidence": round(float(intent.confidence), 3),
    }


planner = KernelPlanner()
