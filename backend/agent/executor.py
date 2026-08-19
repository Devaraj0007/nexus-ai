"""Single-step execution: policy → permission → focus guard → run → verify.

This is the only place in the codebase that calls a tool's executor. Every
path into the operating system goes through here.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ai.reasoning import get_reasoner
from ai.schemas import PlanStep, Verification, VerificationVerdict
from agent.events import Event, bus
from app.config import settings
from automation.registry import ToolError, ToolResult
from automation.screen import Observation, observer
from automation.verifier import verifier
from security.audit import AuditEvent, audit
from security.permissions import permission_broker
from security.policy_engine import PolicyDecision, policy_engine

log = logging.getLogger("nexus.executor")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class StepOutcome:
    """Everything that happened while running one step."""

    success: bool
    result: dict[str, Any] = field(default_factory=dict)
    verification: Verification | None = None
    observation: Observation | None = None
    decision: PolicyDecision | None = None
    error: str = ""
    #: True when the security layer refused; recovery must not route around it.
    policy_blocked: bool = False
    #: True when the desktop changed under us mid-action.
    hijacked: bool = False
    permission_denied: bool = False
    duration_ms: int = 0
    started_at: str = field(default_factory=_now)
    finished_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "result": self.result,
            "verification": self.verification.model_dump(mode="json") if self.verification else {},
            "observation": self.observation.to_dict() if self.observation else {},
            "policy": self.decision.to_dict() if self.decision else {},
            "error": self.error,
            "policy_blocked": self.policy_blocked,
            "hijacked": self.hijacked,
            "permission_denied": self.permission_denied,
            "duration_ms": self.duration_ms,
        }


class StepExecutor:
    def __init__(self) -> None:
        self._reasoner = get_reasoner()

    async def run(
        self,
        step: PlanStep,
        *,
        task_id: str,
        observe_after: bool = True,
    ) -> StepOutcome:
        outcome = StepOutcome(success=False)
        started = asyncio.get_running_loop().time()

        await bus.emit(
            Event.TOOL_SELECTED,
            task_id=task_id,
            message=step.description or step.tool,
            tool=step.tool,
            parameters=step.parameters,
        )

        # ---- 1. Policy ------------------------------------------------
        decision = policy_engine.evaluate(step.tool, step.parameters, task_id=task_id)
        outcome.decision = decision
        await bus.emit(
            Event.SECURITY_CHECK,
            task_id=task_id,
            message=decision.reason,
            **decision.to_dict(),
        )

        if not decision.allowed:
            outcome.error = decision.reason
            outcome.policy_blocked = True
            outcome.finished_at = _now()
            await bus.emit(
                Event.ACTION_FAILED,
                task_id=task_id,
                message=f"Blocked: {decision.reason}",
                tool=step.tool,
                blocked=True,
            )
            return outcome

        # ---- 2. Permission --------------------------------------------
        if decision.requires_permission:
            await bus.emit(
                Event.PERMISSION_REQUIRED,
                task_id=task_id,
                message=f"{step.tool} needs your approval ({decision.risk_level.label})",
                tool=step.tool,
                parameters=step.parameters,
                risk_level=int(decision.risk_level),
            )
            approved = await permission_broker.request(
                task_id=task_id,
                tool=step.tool,
                parameters=step.parameters,
                risk_level=decision.risk_level,
                reason=step.description or decision.reason,
            )
            await bus.emit(
                Event.PERMISSION_RESOLVED,
                task_id=task_id,
                message="approved" if approved else "denied",
                tool=step.tool,
                approved=approved,
            )
            if not approved:
                outcome.error = f"You declined permission for '{step.tool}'"
                outcome.permission_denied = True
                outcome.finished_at = _now()
                return outcome

        # ---- 3. Focus guard (hijack protection, spec §28) --------------
        spec = decision.spec
        guard = None
        if spec is not None and spec.requires_focus:
            guard = await verifier.snapshot_focus()

        # ---- 4. Execute -------------------------------------------------
        await bus.emit(
            Event.ACTION_STARTED,
            task_id=task_id,
            message=step.description or f"Running {step.tool}",
            tool=step.tool,
            parameters=step.parameters,
            risk_level=int(decision.risk_level),
        )
        audit.record(
            AuditEvent.ACTION_STARTED,
            task_id=task_id,
            message=step.tool,
            detail={"parameters": step.parameters},
        )

        assert spec is not None and decision.validated is not None
        try:
            result: ToolResult = await asyncio.wait_for(
                spec.executor(decision.validated), timeout=settings.step_timeout_seconds
            )
        except asyncio.TimeoutError:
            outcome.error = (
                f"'{step.tool}' did not finish within {settings.step_timeout_seconds:.0f}s"
            )
            outcome.finished_at = _now()
            audit.record(AuditEvent.ACTION_FAILED, task_id=task_id, message=outcome.error)
            await bus.emit(
                Event.ACTION_FAILED, task_id=task_id, message=outcome.error, tool=step.tool
            )
            return outcome
        except ToolError as exc:
            outcome.error = exc.message
            outcome.finished_at = _now()
            audit.record(AuditEvent.ACTION_FAILED, task_id=task_id, message=exc.message)
            await bus.emit(
                Event.ACTION_FAILED, task_id=task_id, message=exc.message, tool=step.tool
            )
            return outcome
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a tool crash must not kill the agent
            log.exception("tool %s raised", step.tool)
            outcome.error = f"{type(exc).__name__}: {exc}"[:300]
            outcome.finished_at = _now()
            audit.record(AuditEvent.ACTION_FAILED, task_id=task_id, message=outcome.error)
            await bus.emit(
                Event.ACTION_FAILED, task_id=task_id, message=outcome.error, tool=step.tool
            )
            return outcome

        outcome.result = result.to_dict()

        # ---- 5. Hijack check ----------------------------------------------
        if guard is not None:
            stable, why = await verifier.check_hijack(guard, task_id=task_id)
            if not stable and result.success:
                outcome.hijacked = True
                outcome.error = f"Desktop changed during the action: {why}"
                outcome.finished_at = _now()
                await bus.emit(
                    Event.ACTION_FAILED,
                    task_id=task_id,
                    message=outcome.error,
                    tool=step.tool,
                    hijacked=True,
                )
                return outcome

        # ---- 6. Observe -----------------------------------------------------
        observation: Observation | None = None
        if observe_after:
            try:
                observation = await observer.observe(
                    with_screenshot=True, with_ui_tree=True, with_ocr=False
                )
                outcome.observation = observation
                if observation.screenshot is not None:
                    await bus.emit(
                        Event.SCREENSHOT_UPDATED,
                        task_id=task_id,
                        message="screen captured",
                        path=observation.screenshot.path,
                    )
                await bus.emit(
                    Event.OBSERVATION,
                    task_id=task_id,
                    message=observation.summary(),
                    active_window=observation.active_window.to_dict(),
                )
            except Exception as exc:  # noqa: BLE001 - observation is best-effort
                log.warning("observation failed: %s", exc)

        # ---- 7. Verify -------------------------------------------------------
        await bus.emit(
            Event.VERIFICATION_STARTED, task_id=task_id, message=step.expectation or step.tool
        )
        deterministic = await verifier.verify(
            spec=spec,
            parameters=decision.validated.model_dump(),
            result=outcome.result,
            observation=observation,
        )
        verification = await self._reasoner.verify(
            step=step,
            result=outcome.result,
            observation=observation.to_dict() if observation else None,
            deterministic=deterministic,
        )
        outcome.verification = verification

        audit.record(
            AuditEvent.VERIFICATION_PASSED
            if verification.verdict is VerificationVerdict.PASS
            else AuditEvent.VERIFICATION_FAILED,
            task_id=task_id,
            message=verification.evidence,
            detail={"tool": step.tool, "verdict": verification.verdict.value},
        )
        await bus.emit(
            Event.VERIFICATION_COMPLETED,
            task_id=task_id,
            message=verification.evidence or verification.reasoning,
            verdict=verification.verdict.value,
            confidence=verification.confidence,
        )

        # UNCERTAIN counts as success when the tool itself succeeded — we do not
        # fail a task purely because verification was inconclusive.
        outcome.success = verification.verdict is not VerificationVerdict.FAIL and result.success
        if not outcome.success and not outcome.error:
            outcome.error = result.error or verification.evidence or "verification failed"

        outcome.duration_ms = int((asyncio.get_running_loop().time() - started) * 1000)
        outcome.finished_at = _now()

        if outcome.success:
            audit.record(
                AuditEvent.ACTION_COMPLETED,
                task_id=task_id,
                message=result.message,
                detail={"tool": step.tool, "duration_ms": outcome.duration_ms},
            )
            await bus.emit(
                Event.ACTION_COMPLETED,
                task_id=task_id,
                message=result.message or f"{step.tool} completed",
                tool=step.tool,
                duration_ms=outcome.duration_ms,
                evidence=result.evidence,
            )
        else:
            await bus.emit(
                Event.ACTION_FAILED,
                task_id=task_id,
                message=outcome.error,
                tool=step.tool,
            )

        return outcome


executor = StepExecutor()
