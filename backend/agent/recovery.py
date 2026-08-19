"""Failure recovery.

Recovery may re-order, replace or replan steps. It may never escalate
privileges, and it may never route around a security refusal — a policy block
always ends in `ask_user` or `abort`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ai.reasoning import get_reasoner
from ai.schemas import PlanStep, RecoveryPlan, RecoveryStrategy
from agent.events import Event, bus
from agent.executor import StepOutcome
from app.config import settings
from automation.registry import registry
from security.audit import AuditEvent, audit

log = logging.getLogger("nexus.recovery")


@dataclass
class RecoveryOutcome:
    strategy: RecoveryStrategy
    diagnosis: str
    #: Steps to splice into the plan at the current position.
    steps: list[PlanStep]
    question: str = ""

    @property
    def continues(self) -> bool:
        return self.strategy in {
            RecoveryStrategy.RETRY,
            RecoveryStrategy.ALTERNATE_TOOL,
            RecoveryStrategy.REPLAN,
            RecoveryStrategy.REOBSERVE,
        }


class RecoveryEngine:
    def __init__(self) -> None:
        self._reasoner = get_reasoner()

    async def handle(
        self,
        *,
        task_id: str,
        goal: str,
        step: PlanStep,
        outcome: StepOutcome,
        attempt: int,
    ) -> RecoveryOutcome:
        await bus.emit(
            Event.RECOVERY_STARTED,
            task_id=task_id,
            message=f"Recovering from: {outcome.error}",
            attempt=attempt + 1,
            max_attempts=settings.max_recovery_attempts,
        )
        audit.record(
            AuditEvent.RECOVERY_STARTED,
            task_id=task_id,
            message=outcome.error,
            detail={"tool": step.tool, "attempt": attempt + 1},
        )

        # A user who said "no" is not a failure to work around.
        if outcome.permission_denied:
            return RecoveryOutcome(
                strategy=RecoveryStrategy.ABORT,
                diagnosis="You declined permission for this action.",
                steps=[],
            )

        # The desktop moved underneath us: stop and hand control back.
        if outcome.hijacked:
            return RecoveryOutcome(
                strategy=RecoveryStrategy.ASK_USER,
                diagnosis=outcome.error,
                steps=[],
                question=(
                    "The active window changed unexpectedly, so I stopped to avoid "
                    "acting on the wrong application. Should I continue?"
                ),
            )

        plan: RecoveryPlan = await self._reasoner.recover(
            goal=goal,
            step=step,
            error=outcome.error,
            attempt=attempt,
            observation=outcome.observation.to_dict() if outcome.observation else None,
            policy_blocked=outcome.policy_blocked,
        )

        steps = [s for s in plan.steps if registry.has(s.tool)]

        if plan.strategy is RecoveryStrategy.RETRY:
            steps = [step]
        elif plan.strategy is RecoveryStrategy.REOBSERVE:
            steps = [
                PlanStep(
                    tool="observe_screen",
                    parameters={},
                    description="Take another look at the desktop",
                    expectation="current desktop state captured",
                ),
                step,
            ]

        return RecoveryOutcome(
            strategy=plan.strategy,
            diagnosis=plan.diagnosis or outcome.error,
            steps=steps,
            question=plan.question,
        )


recovery_engine = RecoveryEngine()
