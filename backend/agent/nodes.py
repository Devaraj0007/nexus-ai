"""LangGraph node implementations.

Each node takes the state and returns a partial update. Nodes never touch the
OS directly — they delegate to the executor, which enforces policy.
"""

from __future__ import annotations

import logging
from typing import Any

from ai.nvidia_client import AIUnavailable
from ai.planner import PlanningError, get_planner
from ai.reasoning import get_reasoner
from ai.schemas import FinalResponse, IntentKind, PlanStep, RecoveryStrategy
from agent import (
    checkpoint,
    clarify,
    conditions,
    evaluator,
    goal_manager,
    plan_validator,
    task_decomposer,
)
from agent.events import Event, bus
from agent.executor import executor
from agent.recovery import recovery_engine
from agent.state import AgentState, TaskStatus
from agent.world_state import world
from app.config import settings
from memory import retrieval
from memory.conversation import is_referential
from security.audit import AuditEvent, audit
from security.input_sanitizer import sanitise_user_input, summarise_findings
from security.policy_engine import policy_engine

log = logging.getLogger("nexus.nodes")

#: Set by the runtime; lets nodes see a cancellation without a global import cycle.
_cancel_check: Any = None


def set_cancel_check(fn: Any) -> None:
    global _cancel_check
    _cancel_check = fn


def _cancelled(state: AgentState) -> bool:
    if state.get("cancelled"):
        return True
    if _cancel_check is not None:
        return bool(_cancel_check(state.get("task_id", "")))
    return False


async def _status(state: AgentState, status: TaskStatus, message: str = "") -> None:
    await bus.emit(
        Event.STATUS_CHANGED,
        task_id=state.get("task_id"),
        message=message or status.value,
        status=status.value,
    )


# --------------------------------------------------------------------------


async def understand_intent(state: AgentState) -> dict[str, Any]:
    """Sanitise the request and classify it."""
    task_id = state.get("task_id", "")
    await _status(state, TaskStatus.PLANNING, "understanding your request")
    await bus.emit(Event.AGENT_STARTED, task_id=task_id, message=state.get("request", ""))

    sanitised = sanitise_user_input(state.get("request", ""))
    if sanitised.findings:
        audit.record(
            AuditEvent.INJECTION_DETECTED,
            task_id=task_id,
            message=f"user input contains: {summarise_findings(sanitised.findings)}",
            detail={"findings": sanitised.findings},
        )

    if not sanitised.text:
        return {
            "status": TaskStatus.FAILED.value,
            "error": "The request was empty.",
            "sanitised_request": "",
        }

    return {
        "sanitised_request": sanitised.text,
        "injection_findings": sanitised.findings,
        "status": TaskStatus.PLANNING.value,
    }


async def create_plan(state: AgentState) -> dict[str, Any]:
    """Fast path, then the model."""
    task_id = state.get("task_id", "")
    if _cancelled(state):
        return {"cancelled": True, "status": TaskStatus.CANCELLED.value}
    if state.get("status") == TaskStatus.FAILED.value:
        return {}

    await bus.emit(Event.PLANNING, task_id=task_id, message="planning")

    planner = get_planner()
    sanitised = sanitise_user_input(state.get("sanitised_request", ""))

    # Prior turns let "open the first result" resolve to an actual URL; past
    # successful plans and retrieved documentation are added only when they are
    # relevant. The block is empty for a plain first-turn command, so one-shot
    # requests pay nothing for any of it.
    context = await retrieval.context_for(sanitised.text, task_id=task_id)

    # Rate the request before spending anything on it. The probe is the same
    # regex fast path the planner will use, so the tier matches what actually
    # happens rather than a second guess at difficulty. Referential requests
    # skip the probe for the same reason the planner does: "open the first
    # result" would match the open-application rule and rate as trivial.
    fastpath_steps: int | None = None
    if not is_referential(sanitised.text):
        probe, _ = planner.fast_path(sanitised.text)
        if probe is not None:
            fastpath_steps = len(probe.steps)
    budget = task_decomposer.assess(sanitised.text, fastpath_steps=fastpath_steps)

    try:
        plan, intent = await planner.plan(
            sanitised, task_id=task_id, context=context, max_tokens=budget.max_tokens or 1800
        )
    except PlanningError as exc:
        return {"status": TaskStatus.FAILED.value, "error": str(exc)}
    except AIUnavailable as exc:
        return {
            "status": TaskStatus.FAILED.value,
            "error": (
                f"{exc} Simple commands like 'open notepad' still work without it."
            ),
        }
    except Exception as exc:  # noqa: BLE001
        log.exception("planning crashed")
        return {"status": TaskStatus.FAILED.value, "error": f"Planning failed: {exc}"}

    await bus.emit(
        Event.INTENT_DETECTED,
        task_id=task_id,
        message=intent.goal,
        kind=intent.kind.value,
        confidence=intent.confidence,
    )

    # Human in the loop: a request we understood badly is not a request to
    # guess at. Ask before planning rather than after acting on the wrong one.
    question = clarify.needs_clarification(goal=intent.goal, confidence=intent.confidence)
    if question is not None:
        audit.record(
            AuditEvent.INTENT_DETECTED,
            task_id=task_id,
            message=f"asking for clarification: {question.question}",
            detail=question.to_dict(),
        )
        return {
            "intent": intent.model_dump(mode="json"),
            "plan": [],
            "plan_meta": {"task": intent.goal, "source": plan.source},
            "budget": budget.to_dict(),
            "question": question.question,
            "status": TaskStatus.AWAITING_USER.value,
        }

    if intent.kind is IntentKind.CONVERSATION or not plan.steps:
        return {
            "intent": intent.model_dump(mode="json"),
            "plan": [],
            "plan_meta": {"task": plan.task, "source": plan.source},
            "budget": budget.to_dict(),
            "status": TaskStatus.COMPLETED.value,
        }

    await bus.emit(
        Event.PLAN_CREATED,
        task_id=task_id,
        message=plan.task,
        steps=[
            {"tool": s.tool, "description": s.description, "parameters": s.parameters}
            for s in plan.steps
        ],
        source=plan.source,
    )

    steps = [s.model_dump(mode="json") for s in plan.steps]
    goal_state = goal_manager.build(
        goal=plan.task or intent.goal,
        plan=steps,
        status=TaskStatus.EXECUTING.value,
        complexity=budget.complexity.value,
    )

    await bus.emit(
        Event.STATUS_CHANGED,
        task_id=task_id,
        message=f"{budget.complexity.value} task, {len(steps)} steps",
        status=TaskStatus.EXECUTING.value,
        goal_state=goal_state.to_dict(),
    )

    return {
        "intent": intent.model_dump(mode="json"),
        "plan": steps,
        "plan_meta": {
            "task": plan.task,
            "source": plan.source,
            "expected_outcome": plan.expected_outcome,
            "reasoning": plan.reasoning,
        },
        "budget": budget.to_dict(),
        "goal_state": goal_state.to_dict(),
        "step_index": 0,
        "status": TaskStatus.EXECUTING.value,
    }


async def validate_plan(state: AgentState) -> dict[str, Any]:
    """Pre-flight the whole plan through the policy engine."""
    task_id = state.get("task_id", "")
    # A task that already has an answer — failed, finished, or waiting on the
    # user — has no plan to validate. Without AWAITING_USER here, a
    # clarification request would be re-diagnosed as an empty plan and the
    # question would be replaced by a failure.
    if state.get("status") in {
        TaskStatus.FAILED.value,
        TaskStatus.COMPLETED.value,
        TaskStatus.AWAITING_USER.value,
    }:
        return {}
    if _cancelled(state):
        return {"cancelled": True, "status": TaskStatus.CANCELLED.value}

    steps = state.get("plan", [])

    # Structural first: a plan that cannot work is rejected before the security
    # engine spends anything on deciding whether it would be allowed to.
    report = plan_validator.validate(steps)
    if not report.valid:
        audit.record(
            AuditEvent.PLAN_REJECTED,
            task_id=task_id,
            message=f"structurally invalid: {report.summary()}",
            detail=report.to_dict(),
        )
        return {
            "status": TaskStatus.FAILED.value,
            "error": f"The plan cannot work: {report.summary()}",
            "validation": report.to_dict(),
        }
    if report.warnings:
        log.info("plan warnings: %s", report.summary())

    ok, decisions, reason = policy_engine.validate_plan(steps, task_id=task_id)

    highest = max((int(d.risk_level) for d in decisions), default=0)
    await bus.emit(
        Event.SECURITY_CHECK,
        task_id=task_id,
        message=reason or f"plan approved ({len(steps)} steps, highest risk L{highest})",
        allowed=ok,
        highest_risk=highest,
    )

    if not ok:
        audit.record(AuditEvent.PLAN_REJECTED, task_id=task_id, message=reason)
        return {
            "status": TaskStatus.FAILED.value,
            "error": f"Plan rejected: {reason}",
            "validation": report.to_dict(),
        }

    return {"status": TaskStatus.EXECUTING.value, "validation": report.to_dict()}


async def select_tool(state: AgentState) -> dict[str, Any]:
    """Pick the step at the current index."""
    if _cancelled(state):
        return {"cancelled": True, "status": TaskStatus.CANCELLED.value}

    plan = state.get("plan", [])
    index = state.get("step_index", 0)
    if index >= len(plan):
        return {"current_step": {}, "status": TaskStatus.VERIFYING.value}

    return {
        "current_step": plan[index],
        "status": TaskStatus.EXECUTING.value,
        "iterations": state.get("iterations", 0) + 1,
    }


async def execute_action(state: AgentState) -> dict[str, Any]:
    """Run one step end to end (policy, permission, execute, observe, verify)."""
    task_id = state.get("task_id", "")
    if _cancelled(state):
        return {"cancelled": True, "status": TaskStatus.CANCELLED.value}

    raw = state.get("current_step") or {}
    if not raw:
        return {}

    step = PlanStep.model_validate(raw)
    index = state.get("step_index", 0)

    completed = list(state.get("completed_steps", []))
    failed = list(state.get("failed_steps", []))

    # State-aware execution: if the world already satisfies what this step was
    # for, do not do it again. Opening an application that is open and focused
    # steals focus and wastes a step; the plan is not wrong, it is just no
    # longer necessary.
    if conditions.has_precondition(step.tool):
        desktop = await world.snapshot()
        verdict = conditions.check(step.tool, step.parameters, desktop)

        if verdict.should_skip:
            await bus.emit(
                Event.ACTION_COMPLETED,
                task_id=task_id,
                message=f"skipped {step.tool}: {verdict.reason}",
                tool=step.tool,
                skipped=True,
            )
            audit.record(
                AuditEvent.TOOL_SELECTED,
                task_id=task_id,
                message=f"{step.tool} skipped — {verdict.reason}",
                detail={"tool": step.tool, "precondition": verdict.to_dict()},
            )
            completed.append(
                {
                    "index": index,
                    "tool": step.tool,
                    "parameters": step.parameters,
                    "description": step.description,
                    "expectation": step.expectation,
                    "success": True,
                    "skipped": True,
                    "message": verdict.reason,
                    "error": "",
                    "evidence": None,
                    "data": {},
                    "duration_ms": 0,
                    "risk_level": 0,
                    "verification": {},
                    "started_at": "",
                    "finished_at": "",
                }
            )
            return {
                "completed_steps": completed,
                "step_index": index + 1,
                "error": "",
                "recovery_attempts": 0,
                "goal_state": _goal_state(state, completed, failed),
            }

        if verdict.is_blocked:
            record = {
                "index": index,
                "tool": step.tool,
                "parameters": step.parameters,
                "description": step.description,
                "expectation": step.expectation,
                "success": False,
                "message": "",
                "error": verdict.reason,
                "evidence": None,
                "data": {},
                "duration_ms": 0,
                "risk_level": 0,
                "verification": {},
                "started_at": "",
                "finished_at": "",
            }
            failed.append(record)
            return {
                "failed_steps": failed,
                "error": verdict.reason,
                "status": TaskStatus.RECOVERING.value,
                "_outcome_flags": {
                    "policy_blocked": False,
                    "hijacked": False,
                    "permission_denied": False,
                },
                "goal_state": _goal_state(state, completed, failed),
            }

    outcome = await executor.run(step, task_id=task_id)

    # The machine may have moved. Anything but a pure observation invalidates
    # the snapshot, so the next precondition reads a world that still exists.
    world.invalidate_for_tool(step.tool)

    record = {
        "index": state.get("step_index", 0),
        "tool": step.tool,
        "parameters": step.parameters,
        "description": step.description,
        "expectation": step.expectation,
        "success": outcome.success,
        "message": str(outcome.result.get("message", "")),
        "error": outcome.error,
        "evidence": outcome.result.get("evidence"),
        # Kept so a later turn can resolve "the first result" against it.
        "data": outcome.result.get("data") or {},
        "duration_ms": outcome.duration_ms,
        "risk_level": int(outcome.decision.risk_level) if outcome.decision else 0,
        "verification": outcome.verification.model_dump(mode="json") if outcome.verification else {},
        "started_at": outcome.started_at,
        "finished_at": outcome.finished_at,
    }

    # Collect untrusted text so the summariser can fence it.
    external = list(state.get("external_content", []))
    data = outcome.result.get("data") or {}
    if isinstance(data, dict) and data.get("untrusted"):
        if data.get("text"):
            external.append(str(data["text"])[:6000])
        if data.get("results"):
            external.append(str(data["results"])[:6000])
        if data.get("content"):
            external.append(str(data["content"])[:6000])

    update: dict[str, Any] = {
        "last_result": outcome.result,
        "last_verification": outcome.verification.model_dump(mode="json") if outcome.verification else {},
        "last_observation": outcome.observation.to_dict() if outcome.observation else {},
        "external_content": external,
        "_outcome_flags": {
            "policy_blocked": outcome.policy_blocked,
            "hijacked": outcome.hijacked,
            "permission_denied": outcome.permission_denied,
        },
    }

    if outcome.success:
        completed.append(record)
        update["completed_steps"] = completed
        update["step_index"] = index + 1
        update["error"] = ""
        update["recovery_attempts"] = 0
    else:
        # An optional step that fails does not fail the task.
        if step.optional:
            completed.append(record | {"skipped": True})
            update["completed_steps"] = completed
            update["step_index"] = index + 1
            update["error"] = ""
        else:
            failed.append(record)
            update["failed_steps"] = failed
            update["error"] = outcome.error
            update["status"] = TaskStatus.RECOVERING.value

    update["goal_state"] = _goal_state(state, completed, failed)

    # Checkpoint after each settled step so a crash leaves a record of how far
    # the task got. Nothing here resumes anything — see agent.checkpoint.
    checkpoint.record_progress(
        task_id=task_id,
        request=state.get("request", ""),
        plan=list(state.get("plan", [])),
        completed=completed,
        failed=failed,
        next_index=int(update.get("step_index", index)),
    )
    return update


def _goal_state(
    state: AgentState,
    completed: list[dict[str, Any]],
    failed: list[dict[str, Any]],
) -> dict[str, Any]:
    """Re-project goal progress from the plan and the steps settled so far."""
    meta = state.get("plan_meta", {}) or {}
    budget = state.get("budget", {}) or {}
    return goal_manager.build(
        goal=meta.get("task") or state.get("request", ""),
        plan=state.get("plan", []),
        completed_steps=completed,
        failed_steps=failed,
        status=str(state.get("status", TaskStatus.EXECUTING.value)),
        complexity=str(budget.get("complexity", task_decomposer.Complexity.SIMPLE.value)),
    ).to_dict()


def _plain_summary(status: str, steps: list[dict[str, Any]], error: str) -> FinalResponse:
    """A summary built from the step records, with no model call.

    Only used for tiers the reasoning budget already marked deterministic, and
    only when no external content needs interpreting. The tools' own messages
    are written for a human — using them directly is both faster and more
    accurate than asking a model to paraphrase them.
    """
    done = [s for s in steps if s.get("success") and not s.get("skipped")]
    skipped = [s for s in steps if s.get("skipped")]
    failed = [s for s in steps if not s.get("success")]

    if status == TaskStatus.COMPLETED.value:
        headline = done[-1].get("message") if done else "Done."
        speech = str(headline or "Done.").strip()
        detail_parts = [str(s.get("message", "")).strip() for s in done if s.get("message")]
        if skipped:
            detail_parts.append(
                f"Skipped {len(skipped)} step(s) that were already satisfied."
            )
        return FinalResponse(speech=speech[:300], detail="\n".join(detail_parts)[:2000])

    if status == TaskStatus.CANCELLED.value:
        return FinalResponse(speech="Task cancelled.", detail=error[:2000])

    reason = error or (failed[0].get("error") if failed else "") or "the task did not complete"
    return FinalResponse(
        speech=f"That did not work: {str(reason)[:160]}",
        detail=str(reason)[:2000],
    )


async def recover(state: AgentState) -> dict[str, Any]:
    """Diagnose the failure and splice in a new approach."""
    task_id = state.get("task_id", "")
    if _cancelled(state):
        return {"cancelled": True, "status": TaskStatus.CANCELLED.value}

    raw = state.get("current_step") or {}
    if not raw:
        return {"status": TaskStatus.FAILED.value}

    step = PlanStep.model_validate(raw)
    attempt = state.get("recovery_attempts", 0)
    flags = state.get("_outcome_flags", {}) or {}  # type: ignore[assignment]

    from agent.executor import StepOutcome  # local import: avoids a cycle at import time

    outcome = StepOutcome(
        success=False,
        error=state.get("error", ""),
        policy_blocked=bool(flags.get("policy_blocked")),
        hijacked=bool(flags.get("hijacked")),
        permission_denied=bool(flags.get("permission_denied")),
    )

    result = await recovery_engine.handle(
        task_id=task_id,
        goal=state.get("plan_meta", {}).get("task") or state.get("request", ""),
        step=step,
        outcome=outcome,
        attempt=attempt,
    )

    if result.strategy is RecoveryStrategy.ABORT:
        return {
            "status": TaskStatus.FAILED.value,
            "error": result.diagnosis or state.get("error", ""),
            "recovery_attempts": attempt + 1,
        }

    if result.strategy is RecoveryStrategy.ASK_USER:
        return {
            "status": TaskStatus.AWAITING_USER.value,
            "question": result.question or result.diagnosis,
            "recovery_attempts": attempt + 1,
        }

    # Splice the recovery steps in at the current position.
    plan = list(state.get("plan", []))
    index = state.get("step_index", 0)
    new_steps = [s.model_dump(mode="json") for s in result.steps]

    if result.strategy is RecoveryStrategy.REPLAN:
        plan = plan[:index] + new_steps
    else:
        plan = plan[:index] + new_steps + plan[index + 1 :]

    if len(plan) > settings.max_steps * 2:
        return {
            "status": TaskStatus.FAILED.value,
            "error": "recovery kept growing the plan; stopping to avoid a loop",
        }

    await bus.emit(
        Event.PLAN_CREATED,
        task_id=task_id,
        message=f"revised plan ({result.strategy.value})",
        steps=[{"tool": s["tool"], "description": s.get("description", "")} for s in plan],
        source="recovery",
    )

    return {
        "plan": plan,
        "recovery_attempts": attempt + 1,
        "status": TaskStatus.EXECUTING.value,
        "error": "",
    }


async def finalise(state: AgentState) -> dict[str, Any]:
    """Summarise the outcome for the user."""
    task_id = state.get("task_id", "")
    status = state.get("status", TaskStatus.COMPLETED.value)

    if status not in {
        TaskStatus.FAILED.value,
        TaskStatus.CANCELLED.value,
        TaskStatus.AWAITING_USER.value,
    }:
        status = TaskStatus.COMPLETED.value

    steps = list(state.get("completed_steps", [])) + list(state.get("failed_steps", []))
    external = "\n\n".join(state.get("external_content", []))[:12000]

    # The reasoning budget gates the summary as well as the plan. Measured on a
    # 49B model, "take a screenshot" spent under a second doing the work and
    # ~20s waiting for one sentence about it. A deterministic tier already knows
    # what happened — every step is a tool with a message — so it says so
    # itself. External content still goes to the model: summarising a web page
    # is exactly the job a model is for.
    budget = state.get("budget", {}) or {}
    if not budget.get("use_ai", True) and not external.strip():
        final = _plain_summary(status, steps, state.get("error", ""))
    else:
        final = await get_reasoner().summarise(
        request=state.get("request", ""),
        status=status,
        steps=[
            {
                "tool": s.get("tool"),
                "success": s.get("success"),
                "message": s.get("message"),
                "error": s.get("error"),
            }
            for s in steps
        ],
        external_content=external,
        error=state.get("error", ""),
    )

    # Self-critique: what was wasteful, slow or unverified. Written to the
    # record and shown to the user; never fed back as an instruction, and never
    # able to change the agent's own configuration.
    evaluation = evaluator.evaluate(
        status=status,
        steps=steps,
        recovery_attempts=int(state.get("recovery_attempts", 0) or 0),
    )

    payload = final.model_dump()
    if state.get("question"):
        payload["question"] = state["question"]

    event = {
        TaskStatus.COMPLETED.value: Event.TASK_COMPLETED,
        TaskStatus.FAILED.value: Event.TASK_FAILED,
        TaskStatus.CANCELLED.value: Event.TASK_CANCELLED,
        TaskStatus.AWAITING_USER.value: Event.QUESTION_ASKED,
    }.get(status, Event.TASK_COMPLETED)

    await bus.emit(
        event,
        task_id=task_id,
        message=payload.get("speech", ""),
        status=status,
        detail=payload.get("detail", ""),
        steps_completed=len(state.get("completed_steps", [])),
        steps_failed=len(state.get("failed_steps", [])),
    )
    audit.record(
        AuditEvent.TASK_COMPLETED if status == TaskStatus.COMPLETED.value else AuditEvent.TASK_FAILED,
        task_id=task_id,
        message=payload.get("speech", ""),
        detail={"status": status},
    )

    return {
        "final": payload,
        "status": status,
        "evaluation": evaluation.to_dict(),
        "goal_state": _goal_state(
            state,
            list(state.get("completed_steps", [])),
            list(state.get("failed_steps", [])),
        )
        | {"status": status},
    }


# --------------------------------------------------------------------------
# Routing
# --------------------------------------------------------------------------


def route_after_plan(state: AgentState) -> str:
    status = state.get("status")
    if state.get("cancelled") or status == TaskStatus.CANCELLED.value:
        return "finalise"
    if status in {
        TaskStatus.FAILED.value,
        TaskStatus.COMPLETED.value,
        TaskStatus.AWAITING_USER.value,
    }:
        return "finalise"
    return "select_tool"


def route_after_select(state: AgentState) -> str:
    if state.get("cancelled"):
        return "finalise"
    if not state.get("current_step"):
        return "finalise"
    if state.get("iterations", 0) > settings.max_graph_iterations:
        return "finalise"
    return "execute_action"


def route_after_execute(state: AgentState) -> str:
    if state.get("cancelled"):
        return "finalise"

    status = state.get("status")
    if status == TaskStatus.RECOVERING.value:
        if state.get("recovery_attempts", 0) >= settings.max_recovery_attempts:
            return "finalise"
        return "recover"

    plan = state.get("plan", [])
    if state.get("step_index", 0) >= len(plan):
        return "finalise"

    if state.get("iterations", 0) > settings.max_graph_iterations:
        return "finalise"

    return "select_tool"


def route_after_recover(state: AgentState) -> str:
    status = state.get("status")
    if state.get("cancelled") or status in {
        TaskStatus.FAILED.value,
        TaskStatus.AWAITING_USER.value,
        TaskStatus.CANCELLED.value,
    }:
        return "finalise"
    if state.get("iterations", 0) > settings.max_graph_iterations:
        return "finalise"
    return "select_tool"
