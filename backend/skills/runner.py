"""Skill execution (phase 13, steps 12, 13, 22).

One entry point, `run_skill`, and it is the only way a skill executes. It builds
the `ExecutionContext`, checks everything that must be true before the skill's
own code gets a turn, runs it under a hard timeout, and returns the standard
result shape whatever happened.

The order of the pre-flight checks is deliberate, cheapest and most fatal first:

    exists -> not blocked -> enabled -> valid -> dependencies -> permissions
           -> build context -> run -> verify -> record

Every one of those failures returns a `SkillResult` with a standard error code
rather than raising, because a skill failing is a normal outcome that a workflow
step or an API caller has to be able to reason about. The only things that
propagate are programming errors, and those are caught at the boundary and
turned into EXECUTION_FAILED so one bad skill cannot take down the process.

Declarative skills are executed here too, by walking their manifest steps. That
keeps the two kinds genuinely interchangeable to every caller: a workflow
invoking a skill does not know or care which kind it got.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from agent.events import Event, bus
from security.audit import AuditEvent, audit
from skills.context import SkillContext, SkillRefused
from skills.models import (
    ExecutionContext,
    PermissionGrant,
    SkillError,
    SkillKind,
    SkillRecord,
    SkillResult,
    SkillStatus,
    SkillTrust,
)
from skills.registry import registry
from skills.store import executions as execution_store

log = logging.getLogger("nexus.skills.runner")


def _finish(result: SkillResult, started: float) -> SkillResult:
    from datetime import datetime, timezone

    result.duration_ms = int((time.perf_counter() - started) * 1000)
    result.finished_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    execution_store.record_execution(result)
    return result


def effective_grants(
    record: SkillRecord, once: list[PermissionGrant] | None = None
) -> list[PermissionGrant]:
    """Persistent grants plus any ALLOW ONCE grants for this run (step 6)."""
    return [g for g in record.granted if g.persistent] + list(once or [])


async def run_skill(
    skill_id: str,
    inputs: dict[str, Any] | None = None,
    *,
    once_grants: list[PermissionGrant] | None = None,
    parent_id: str = "",
    timeout: float | None = None,
) -> SkillResult:
    """Execute one skill. Never raises for an ordinary failure."""
    started = time.perf_counter()
    skill_id = (skill_id or "").strip().lower()
    record = registry.get(skill_id)

    # ---- 1. exists ---------------------------------------------------
    if record is None:
        return _finish(
            SkillResult.failure(
                SkillError.SKILL_NOT_FOUND, f"no skill '{skill_id}' is installed",
                skill_id=skill_id,
            ),
            started,
        )

    base = {
        "skill_id": record.skill_id,
        "skill_version": record.version,
    }

    # ---- 2. trust ----------------------------------------------------
    if record.trust is SkillTrust.BLOCKED:
        return _finish(
            SkillResult.failure(
                SkillError.TRUST_REFUSED, f"'{skill_id}' is blocked and will not run", **base
            ),
            started,
        )

    # ---- 3. enabled --------------------------------------------------
    # A disabled skill must not execute or be reachable from a workflow.
    if record.status is not SkillStatus.ENABLED:
        return _finish(
            SkillResult.failure(
                SkillError.SKILL_DISABLED,
                f"'{skill_id}' is {record.status.value}, not enabled",
                **base,
            ),
            started,
        )

    # ---- 4. dependencies ---------------------------------------------
    # Checked *before* general validation, which would also catch a missing
    # dependency but report it as the generic SKILL_INVALID. The specific code
    # is the useful one — it tells the caller what to install.
    for dependency in record.manifest.get("dependencies", []) or []:
        name = (
            dependency.get("skill") if isinstance(dependency, dict) else str(dependency)
        )
        name = str(name or "").strip().lower()
        if not name:
            continue
        needed = registry.get(name)
        if needed is None or needed.status is not SkillStatus.ENABLED:
            return _finish(
                SkillResult.failure(
                    SkillError.DEPENDENCY_MISSING,
                    f"'{skill_id}' needs '{name}', which is not installed and enabled",
                    **base,
                ),
                started,
            )

    # ---- 5. still valid ----------------------------------------------
    # Re-validated at execution time, not only at install time: a tool it
    # depends on may have been removed since.
    from skills.manifest import validate_manifest

    report = validate_manifest(
        record.manifest,
        nexus_version=_nexus_version(),
        known_skills=registry.versions(),
        enabled_skills=registry.enabled_ids(),
    )
    if not report.valid:
        return _finish(
            SkillResult.failure(
                SkillError.SKILL_INVALID,
                f"'{skill_id}' is no longer valid: {report.summary()}",
                **base,
            ),
            started,
        )

    # ---- 6. permissions ----------------------------------------------
    grants = effective_grants(record, once_grants)
    held = {g.permission for g in grants}
    missing = [p for p in record.declared_permissions if p not in held]
    if missing:
        return _finish(
            SkillResult.failure(
                SkillError.PERMISSION_DENIED,
                "not granted: " + ", ".join(p.value for p in missing),
                **base,
            ),
            started,
        )

    # ---- 7. context ---------------------------------------------------
    limits = record.limits.clamped()
    budget = min(timeout or limits.max_runtime_seconds, limits.max_runtime_seconds)

    execution = ExecutionContext(
        skill_id=record.skill_id,
        skill_version=record.version,
        inputs=dict(inputs or {}),
        permissions=grants,
        limits=limits,
        parent_id=parent_id,
        timeout=budget,
    )
    ctx = SkillContext(
        execution, declared_tools=record.declared_tools, skill_name=record.name or record.skill_id
    )

    await bus.emit(
        Event.SKILL_STARTED,
        task_id=execution.execution_id,
        message=f"{record.name or record.skill_id} started",
        skill_id=record.skill_id,
        skill_version=record.version,
        execution_id=execution.execution_id,
        parent_id=parent_id,
    )
    audit.record(
        AuditEvent.SKILL_EXECUTED,
        task_id=execution.execution_id,
        message=f"{record.skill_id} v{record.version}",
        detail={
            "skill_id": record.skill_id,
            "tools": record.declared_tools,
            "permissions": [p.value for p in record.declared_permissions],
            # Inputs are recorded by key only. A skill input is caller-supplied
            # and could be anything, including a credential someone pasted.
            "input_keys": sorted(str(k) for k in execution.inputs)[:20],
        },
    )

    # ---- 8. run -------------------------------------------------------
    result = SkillResult(execution_id=execution.execution_id, **base)
    try:
        if record.kind is SkillKind.PYTHON:
            output = await asyncio.wait_for(_run_python(record, ctx), timeout=budget)
        else:
            output = await asyncio.wait_for(_run_declarative(record, ctx), timeout=budget)
        result.output = output if isinstance(output, dict) else {"value": output}

    except asyncio.TimeoutError:
        result = SkillResult.failure(
            SkillError.TIMEOUT, f"'{skill_id}' exceeded its {budget:.0f}s limit",
            execution_id=execution.execution_id, **base,
        )
    except SkillRefused as exc:
        result = SkillResult.failure(
            exc.code, exc.message, execution_id=execution.execution_id, **base
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - one bad skill must not kill Nexus
        log.exception("skill %s raised", skill_id)
        result = SkillResult.failure(
            SkillError.EXECUTION_FAILED,
            f"{type(exc).__name__}: {exc}"[:300],
            execution_id=execution.execution_id,
            **base,
        )

    result.tool_calls = ctx.tool_calls

    # ---- 9. verify ----------------------------------------------------
    if result.ok:
        try:
            instance = registry.instance(skill_id)
            if instance is not None and hasattr(instance, "verify"):
                result.verification = await instance.verify(ctx, result.output)
            else:
                result.verification = _default_verification(ctx)
        except Exception as exc:  # noqa: BLE001 - a failed self-check is not a crash
            result.verification = {
                "method": "none",
                "verdict": "unknown",
                "detail": f"the skill's own check failed: {exc}"[:200],
            }

        if str(result.verification.get("verdict")) == "fail":
            result.status = "failed"
            result.error_code = SkillError.VERIFICATION_FAILED
            result.errors.append(
                str(result.verification.get("detail") or "verification failed")
            )
    else:
        result.verification = _default_verification(ctx)

    if ctx.logs:
        result.output.setdefault("_notes", ctx.logs[-20:])

    await bus.emit(
        Event.SKILL_COMPLETED if result.ok else Event.SKILL_FAILED,
        task_id=execution.execution_id,
        message=(
            f"{record.name or record.skill_id} finished"
            if result.ok
            else "; ".join(result.errors)[:200]
        ),
        skill_id=record.skill_id,
        execution_id=execution.execution_id,
        error_code=result.error_code.value if result.error_code else None,
        tool_calls=len(result.tool_calls),
    )

    _record_telemetry(record, result)
    return _finish(result, started)


async def _run_python(record: SkillRecord, ctx: SkillContext) -> dict[str, Any]:
    instance = registry.instance(record.skill_id)
    if instance is None:
        # The record says PYTHON but nothing was loaded, which is what happens
        # when trust was withdrawn after installation. Refusing is correct.
        raise SkillRefused(
            SkillError.TRUST_REFUSED,
            f"'{record.skill_id}' has no loaded implementation; its code is not trusted",
        )
    return await instance.run(ctx)


async def _run_declarative(record: SkillRecord, ctx: SkillContext) -> dict[str, Any]:
    """Walk a declarative skill's manifest steps.

    Inputs reach a step through `from_input`, which maps a parameter name to an
    input name and **assigns** the value. There is no interpolation and no
    expression: the value that arrives is the value the caller passed.
    """
    from skills.manifest import SkillManifest

    manifest = SkillManifest.model_validate(record.manifest)
    output: dict[str, Any] = {}

    for index, step in enumerate(manifest.steps, start=1):
        parameters = dict(step.parameters)
        for parameter_name, input_name in step.from_input.items():
            if input_name in ctx.inputs:
                parameters[parameter_name] = ctx.inputs[input_name]

        try:
            outcome = await ctx.call_tool(step.tool, **parameters)
        except SkillRefused:
            if step.optional:
                ctx.note(f"step {index} ({step.tool}) was refused and is optional; skipped")
                continue
            raise

        key = step.output_key or f"step_{index}_{step.tool}"
        output[key] = outcome.to_dict()

        if not outcome.success and not step.optional:
            raise SkillRefused(
                SkillError.EXECUTION_FAILED,
                f"step {index} ({step.tool}) failed: {outcome.error}",
            )

    return output


def _default_verification(ctx: SkillContext) -> dict[str, Any]:
    verdicts = [c.verification for c in ctx.tool_calls]
    if not verdicts:
        return {"method": "none", "verdict": "unknown", "detail": "no tool calls were made"}
    if "fail" in verdicts:
        verdict = "fail"
    elif all(v == "pass" for v in verdicts):
        verdict = "pass"
    else:
        verdict = "uncertain"
    return {
        "method": "tool_verification",
        "verdict": verdict,
        "detail": f"{verdicts.count('pass')}/{len(verdicts)} tool call(s) verified",
    }


def _nexus_version() -> str:
    from app import version

    return version.VERSION


def _record_telemetry(record: SkillRecord, result: SkillResult) -> None:
    """One row per execution, for the Phase 11 dataset (steps 22, 27).

    Tool names, counts, durations and outcomes. Never inputs or outputs — that
    is where a path, a query or a pasted credential would be. This is telemetry,
    not learning: nothing here ranks or adapts, which the spec defers.
    """
    try:
        from intelligence.profiles import profiles, strategy_id
        from intelligence.telemetry import StageTiming, TaskOutcome, learning_log

        applications = [str(a) for a in record.manifest.get("applications", [])]
        application = applications[0] if applications else ""
        profile = profiles.get(application or "unknown")
        method = profile.preferred_method.value if profile.preferred_method else "unknown"

        verdict = str(result.verification.get("verdict", "unknown"))
        learning_log.record(
            TaskOutcome(
                task_id=result.execution_id,
                goal=record.name or record.skill_id,
                application=application,
                strategy=strategy_id(application or "skill", method, record.skill_id),
                complexity="skill",
                tools=[c.tool for c in result.tool_calls],
                observation_sources=[s.value for s in profile.observation_sources[:2]],
                step_count=len(result.tool_calls),
                completed_count=sum(1 for c in result.tool_calls if c.success),
                failed_count=sum(1 for c in result.tool_calls if not c.success),
                success=result.ok,
                verification=verdict if verdict in {"pass", "fail", "uncertain"} else "unknown",
                # Nothing measured a confidence for a skill run, so it stays
                # null rather than being defaulted into the training set.
                confidence=None,
                timings=StageTiming(
                    execution_ms=sum(c.duration_ms for c in result.tool_calls),
                    total_ms=result.duration_ms,
                ),
                environment={"skill_version": record.version, "kind": record.kind.value},
            )
        )
    except Exception as exc:  # noqa: BLE001 - telemetry must never fail a run
        log.debug("could not record skill telemetry: %s", exc)
