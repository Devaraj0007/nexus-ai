"""The Nexus Intelligence Kernel (sections 1, 4, 11, 12, 13).

One pipeline, run identically whether the request arrived as text, as speech,
as an API call, or as a named skill, workflow or remote task:

    INPUT -> CONTEXT -> INTENT -> PLAN -> CAPABILITY -> RISK -> POLICY
          -> PERMISSION -> EXECUTION -> OBSERVATION -> VERIFICATION
          -> RECOVERY (if required) -> RESULT -> TELEMETRY

The kernel coordinates; it does not re-implement. Intent and planning come from
`ai.planner`, capability resolution from the four registries, the decision from
`security.policy_engine`, the prompt from `security.permissions`, the action
from whichever of the five providers `kernel.execution` routes to, verification
from `automation.verifier` by way of the executor, and recovery from
`agent.recovery`.

What the kernel *does* own is the property none of those can enforce alone:
**the order**. A caller cannot reach a provider without a resolved capability
and a policy decision, because the state machine has no edge that gets there.
An AI cannot reach the operating system, because the only thing it produces is
a list of capability names, and every one of them is resolved and gated before
anything runs. That is what makes the kernel the enforcement boundary rather
than a place where the stages happen to be called in a sensible order.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from agent.events import Event, bus
from kernel.capabilities import resolve
from kernel.execution import unified_executor
from kernel.models import (
    ActionResult,
    ActionStatus,
    CapabilityResolution,
    ExecutionKind,
    ExecutionStatus,
    KernelError,
    KernelExecutionContext,
    KernelLimits,
    KernelPlanStep,
    KernelResult,
    KernelState,
    Provider,
    ProviderHandles,
    StepRecord,
    VerificationState,
)
from kernel.planner import KernelPlanningError, explicit_plan, intent_to_dict, planner
from kernel.policy import gate
from kernel.store import store
from kernel.telemetry import metrics
from security.audit import AuditEvent, audit
from security.risk_classifier import RiskLevel

log = logging.getLogger("nexus.kernel")

#: Ceiling on kernel executions running at once, across every caller. One
#: desktop, and a second execution driving it is not parallelism.
MAX_CONCURRENT_EXECUTIONS = 4


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


class PauseGate:
    """A pause honoured only where it is real.

    An execution waits on this between steps. It is not offered mid-action:
    stopping a keystroke halfway through is not a pause, and reporting one
    would be a lie the UI then shows to the user.
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self._event.set()
        self.requested = False

    def request(self) -> None:
        self.requested = True
        self._event.clear()

    def release(self) -> None:
        self.requested = False
        self._event.set()

    @property
    def paused(self) -> bool:
        return not self._event.is_set()

    async def wait(self) -> None:
        await self._event.wait()


class NexusKernel:
    """The one object every execution path goes through."""

    def __init__(self) -> None:
        self._contexts: dict[str, KernelExecutionContext] = {}
        self._results: dict[str, KernelResult] = {}
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._handles: dict[str, ProviderHandles] = {}
        self._pauses: dict[str, PauseGate] = {}
        self._cancelled: set[str] = set()
        self._semaphore: asyncio.Semaphore | None = None
        #: Held off the context on purpose: a parameter is where a path or a
        #: pasted credential would be, and the context is written to disk.
        self._pending_parameters: dict[str, dict[str, Any]] = {}
        self._pending_tools: dict[str, str] = {}

    # -- public API ------------------------------------------------------
    def _gate(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(MAX_CONCURRENT_EXECUTIONS)
        return self._semaphore

    async def submit(
        self,
        request: str = "",
        *,
        kind: ExecutionKind = ExecutionKind.DIRECT,
        source: str = "text",
        user_id: str = "local",
        target_device: str = "",
        tool: str = "",
        skill_id: str = "",
        workflow_id: str = "",
        parameters: dict[str, Any] | None = None,
        limits: KernelLimits | None = None,
        context_hint: str = "",
    ) -> KernelExecutionContext:
        """Create an execution and start it. Returns as soon as it is created."""
        context = self._create(
            request=request,
            kind=kind,
            source=source,
            user_id=user_id,
            target_device=target_device,
            tool=tool,
            skill_id=skill_id,
            workflow_id=workflow_id,
            parameters=parameters,
            limits=limits,
            context_hint=context_hint,
        )
        await self._announce(context)
        self._tasks[context.execution_id] = asyncio.create_task(self._drive(context))
        return context

    async def execute(
        self,
        request: str = "",
        *,
        kind: ExecutionKind = ExecutionKind.DIRECT,
        source: str = "text",
        user_id: str = "local",
        target_device: str = "",
        tool: str = "",
        skill_id: str = "",
        workflow_id: str = "",
        parameters: dict[str, Any] | None = None,
        limits: KernelLimits | None = None,
        context_hint: str = "",
    ) -> KernelResult:
        """Create an execution and wait for its result."""
        context = await self.submit(
            request,
            kind=kind,
            source=source,
            user_id=user_id,
            target_device=target_device,
            tool=tool,
            skill_id=skill_id,
            workflow_id=workflow_id,
            parameters=parameters,
            limits=limits,
            context_hint=context_hint,
        )
        return await self.wait_for(context.execution_id)

    async def wait_for(
        self, execution_id: str, *, timeout: float | None = None
    ) -> KernelResult:
        handle = self._tasks.get(execution_id)
        if handle is not None and not handle.done():
            try:
                if timeout is None:
                    await asyncio.shield(handle)
                else:
                    await asyncio.wait_for(asyncio.shield(handle), timeout=timeout)
            except asyncio.CancelledError:
                pass
            except asyncio.TimeoutError:
                raise
        result = self._results.get(execution_id)
        if result is None:
            raise KeyError(execution_id)
        return result

    # -- inspection ------------------------------------------------------
    def get(self, execution_id: str) -> KernelExecutionContext | None:
        return self._contexts.get(execution_id)

    def state(self, execution_id: str) -> KernelState | None:
        context = self._contexts.get(execution_id)
        return context.state if context else None

    def result(self, execution_id: str) -> KernelResult | None:
        return self._results.get(execution_id)

    def snapshot(self, execution_id: str) -> dict[str, Any] | None:
        """The live context if it is in memory, otherwise the stored record."""
        context = self._contexts.get(execution_id)
        if context is not None:
            return context.to_dict()
        return store.find(execution_id)

    def active(self) -> list[dict[str, Any]]:
        return [
            c.to_dict(include_timeline=False)
            for c in self._contexts.values()
            if not c.state.terminal
        ]

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = store.history(limit=limit)
        seen = {row.get("execution_id") for row in rows}
        live = [
            self._results[c.execution_id].to_dict()
            for c in self._contexts.values()
            if c.execution_id in self._results and c.execution_id not in seen
        ]
        return (live + rows)[:limit]

    # -- control (sections 11, 12) --------------------------------------
    async def cancel(self, execution_id: str, *, reason: str = "cancelled by the operator") -> bool:
        """Stop an execution and propagate the cancellation to real work.

        After this returns, no new action begins for this execution. Work
        already handed to another subsystem is cancelled *there* -- the kernel
        does not merely stop watching it.
        """
        context = self._contexts.get(execution_id)
        handle = self._tasks.get(execution_id)
        if context is None and handle is None:
            return False

        self._cancelled.add(execution_id)

        # Release a paused execution first, or it would sit on the gate rather
        # than notice it has been cancelled.
        pause = self._pauses.get(execution_id)
        if pause is not None:
            pause.release()

        from security.permissions import permission_broker

        await permission_broker.cancel_task_requests(execution_id)
        await self._propagate_cancel(execution_id)

        if handle is not None and not handle.done():
            handle.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(handle), timeout=10.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

        if context is not None and not context.state.terminal:
            context.transition(KernelState.CANCELLED, message=reason)
            await self._settle(context, ExecutionStatus.CANCELLED, KernelError.CANCELLED, reason)
        return True

    async def _propagate_cancel(self, execution_id: str) -> None:
        handles = self._handles.get(execution_id)
        if handles is None:
            return

        for task_id in list(handles.remote_task_ids):
            try:
                from distributed.dispatch import dispatcher

                await dispatcher.cancel(task_id)
            except Exception as exc:  # noqa: BLE001 - keep cancelling the rest
                log.debug("could not cancel remote task %s: %s", task_id, exc)

        for run_id in list(handles.workflow_execution_ids):
            try:
                from workflows.manager import manager as workflow_manager

                await workflow_manager.cancel(run_id)
            except Exception as exc:  # noqa: BLE001
                log.debug("could not cancel workflow run %s: %s", run_id, exc)

    async def pause(self, execution_id: str) -> tuple[bool, str]:
        """Pause at the next safe boundary, or say plainly that it cannot be."""
        context = self._contexts.get(execution_id)
        if context is None:
            return False, "no such execution"
        if context.state.terminal:
            return False, KernelError.PAUSE_UNSUPPORTED.value

        handles = self._handles.get(execution_id)

        # Work that lives in another subsystem is paused by that subsystem or
        # not at all. Claiming otherwise would leave a "paused" workflow still
        # opening windows.
        if handles is not None and handles.workflow_execution_ids:
            from workflows.manager import manager as workflow_manager

            ok, detail = await workflow_manager.pause(handles.workflow_execution_ids[-1])
            if ok:
                context.paused = True
                await self._emit(context, Event.KERNEL_EXECUTION_PAUSED, detail)
                return True, detail
            return False, KernelError.PAUSE_UNSUPPORTED.value

        if handles is not None and handles.remote_task_ids:
            from distributed.dispatch import dispatcher

            ok, detail = await dispatcher.pause(handles.remote_task_ids[-1])
            if ok:
                context.paused = True
                await self._emit(context, Event.KERNEL_EXECUTION_PAUSED, detail)
                return True, detail
            return False, KernelError.PAUSE_UNSUPPORTED.value

        # A local execution pauses between steps. If none remain, there is no
        # boundary left to pause at.
        remaining = len(context.plan.steps) - len(context.steps)
        if remaining <= 0:
            return False, KernelError.PAUSE_UNSUPPORTED.value

        gate_ = self._pauses.setdefault(execution_id, PauseGate())
        gate_.request()
        await self._emit(context, Event.KERNEL_EXECUTION_PAUSED, "pausing at the next step boundary")
        return True, "pausing at the next step boundary"

    async def resume(self, execution_id: str) -> tuple[bool, str]:
        context = self._contexts.get(execution_id)
        if context is None:
            return False, "no such execution"

        handles = self._handles.get(execution_id)
        if handles is not None and handles.workflow_execution_ids:
            from workflows.manager import manager as workflow_manager

            ok, detail = await workflow_manager.resume(handles.workflow_execution_ids[-1])
            if ok:
                context.paused = False
                await self._emit(context, Event.KERNEL_EXECUTION_RESUMED, detail)
            return ok, detail

        if handles is not None and handles.remote_task_ids:
            from distributed.dispatch import dispatcher

            outcome = await dispatcher.resume(handles.remote_task_ids[-1])
            if outcome.dispatched:
                context.paused = False
                await self._emit(context, Event.KERNEL_EXECUTION_RESUMED, outcome.reason)
            return outcome.dispatched, outcome.reason

        gate_ = self._pauses.get(execution_id)
        if gate_ is None or not gate_.requested:
            return False, "that execution is not paused"
        gate_.release()
        context.paused = False
        await self._emit(context, Event.KERNEL_EXECUTION_RESUMED, "resumed")
        return True, "resumed"

    async def cancel_all(self, *, reason: str = "emergency stop") -> int:
        count = 0
        for execution_id in list(self._contexts):
            context = self._contexts[execution_id]
            if context.state.terminal:
                continue
            if await self.cancel(execution_id, reason=reason):
                count += 1
        return count

    def startup(self) -> dict[str, Any]:
        """Report executions a previous process did not settle. Never resumes."""
        stranded = store.sweep()
        for row in stranded:
            log.warning(
                "kernel execution %s was interrupted in state %s; not resumed",
                row.get("execution_id"), row.get("state"),
            )
        return {"interrupted": len(stranded), "concurrency": MAX_CONCURRENT_EXECUTIONS}

    # -- construction ----------------------------------------------------
    def _create(
        self,
        *,
        request: str,
        kind: ExecutionKind,
        source: str,
        user_id: str,
        target_device: str,
        tool: str,
        skill_id: str,
        workflow_id: str,
        parameters: dict[str, Any] | None,
        limits: KernelLimits | None,
        context_hint: str = "",
    ) -> KernelExecutionContext:
        from distributed.identity import local

        try:
            source_device = local.device_id
        except Exception:  # noqa: BLE001 - identity is not required to run locally
            source_device = ""

        context = KernelExecutionContext(
            request=request,
            kind=kind,
            source=source,
            user_id=user_id or "local",
            source_device=source_device,
            target_device=(target_device or "").strip(),
            skill=(skill_id or "").strip().lower(),
            workflow=(workflow_id or "").strip(),
            limits=(limits or KernelLimits()).clamped(),
        )
        context.context = {
            "tool": (tool or "").strip(),
            "parameters_keys": sorted(str(k) for k in (parameters or {})),
            # A caller-supplied note about what came before -- a spoken
            # follow-up's antecedent, for instance. Provenance, not content:
            # `perception.voice_context` labels it as coming from an earlier
            # turn so the planner weighs it as such.
            "_hint": (context_hint or "").strip()[:400],
        }
        # Parameters are held on the plan step, not copied into `context`: the
        # context is serialised into events and history, and a parameter is
        # where a path or a pasted secret would be.
        self._contexts[context.execution_id] = context
        self._handles[context.execution_id] = ProviderHandles()
        self._pending_parameters[context.execution_id] = dict(parameters or {})
        self._pending_tools[context.execution_id] = (tool or "").strip()
        return context

    async def _announce(self, context: KernelExecutionContext) -> None:
        store.save(context)
        store.record_event(context.execution_id, "created", state=context.state.value)
        audit.record(
            AuditEvent.TASK_STARTED,
            task_id=context.execution_id,
            message=f"kernel execution: {context.request[:160] or context.kind.value}",
            detail={
                "kind": context.kind.value,
                "source": context.source,
                "device": context.device,
                "limits": context.limits.to_dict(),
            },
        )
        await self._emit(
            context,
            Event.KERNEL_EXECUTION_CREATED,
            context.request[:200] or context.kind.value,
            kind=context.kind.value,
            device=context.device,
        )

    # -- the pipeline ----------------------------------------------------
    async def _drive(self, context: KernelExecutionContext) -> None:
        async with self._gate():
            if context.execution_id in self._cancelled:
                context.transition(KernelState.CANCELLED, message="cancelled before it started")
                await self._settle(
                    context, ExecutionStatus.CANCELLED, KernelError.CANCELLED,
                    "cancelled before it started",
                )
                return
            try:
                await self._run(context)
            except asyncio.CancelledError:
                if not context.state.terminal:
                    context.transition(KernelState.CANCELLED, message="cancelled")
                    await self._settle(
                        context, ExecutionStatus.CANCELLED, KernelError.CANCELLED, "cancelled"
                    )
                raise
            except Exception as exc:  # noqa: BLE001 - a crash must still produce a result
                log.exception("kernel execution %s crashed", context.execution_id)
                message = f"{type(exc).__name__}: {exc}"[:300]
                context.add_error(message, KernelError.EXECUTION_FAILED)
                if not context.state.terminal:
                    context.transition(KernelState.FAILED, message=message)
                await self._settle(
                    context, ExecutionStatus.FAILED, KernelError.EXECUTION_FAILED, message
                )

    async def _run(self, context: KernelExecutionContext) -> None:
        context.started_monotonic = time.perf_counter()

        # ---- CONTEXT -------------------------------------------------
        started = time.perf_counter()
        context.transition(KernelState.CONTEXT_BUILDING)
        await self._build_context(context)
        context.timings.context_ms = _ms(started)

        # ---- INTENT --------------------------------------------------
        started = time.perf_counter()
        context.transition(KernelState.INTENT_ANALYSIS)
        if not await self._resolve_intent(context):
            return
        context.timings.intent_ms = _ms(started)

        # ---- PLAN ----------------------------------------------------
        started = time.perf_counter()
        context.transition(KernelState.PLANNING)
        if not await self._build_plan(context):
            return
        context.timings.planning_ms = _ms(started)

        # ---- CAPABILITY ----------------------------------------------
        started = time.perf_counter()
        context.transition(KernelState.CAPABILITY_RESOLUTION)
        if not await self._resolve_capabilities(context):
            return
        context.timings.capability_ms = _ms(started)

        # ---- RISK + POLICY + PERMISSION ------------------------------
        started = time.perf_counter()
        context.transition(KernelState.POLICY_CHECK)
        if not await self._check_policy(context):
            return
        context.timings.policy_ms = _ms(started)

        # ---- EXECUTION -----------------------------------------------
        store.save(context)
        await self._emit(
            context, Event.KERNEL_EXECUTION_STARTED,
            f"executing {len(context.plan.steps)} step(s)",
            steps=len(context.plan.steps),
        )
        await self._execute_plan(context)

    # -- stages -----------------------------------------------------------
    async def _build_context(self, context: KernelExecutionContext) -> None:
        """Gather what the planner needs, and nothing it does not.

        Conversation history and the cached desktop snapshot. Both are read
        through the modules that own them; neither is stored on the context
        beyond a short summary, because the context is written to disk.
        """
        summary: dict[str, Any] = {"device": context.device, "source": context.source}

        try:
            from memory.conversation import conversation

            history = conversation.context_block(context.request) if context.request else ""
            summary["conversation"] = bool(history)
            context.context["_history"] = history
        except Exception as exc:  # noqa: BLE001 - memory is advisory
            log.debug("conversation context unavailable: %s", exc)
            context.context["_history"] = ""

        # A caller's note about what preceded this request -- a spoken
        # follow-up's antecedent, resolved by `perception.voice_context`. It is
        # prefixed with its provenance rather than blended into the history, so
        # the planner can tell a remembered turn from the user's own words.
        hint = str(context.context.get("_hint") or "")
        if hint:
            context.context["_history"] = (
                f"[carried forward from the previous command] {hint}\n"
                + str(context.context.get("_history") or "")
            ).strip()
            summary["context_hint"] = True

        try:
            from agent.world_state import world

            snapshot = world.cached()
            if snapshot is not None:
                summary["active_application"] = snapshot.active_application
        except Exception as exc:  # noqa: BLE001
            log.debug("world state unavailable: %s", exc)

        # Phase 18: the approved context this request actually turns on --
        # relevant preferences, the project it belongs to, what is known about
        # the application in play. Selected, not dumped: `for_task` reports
        # what it excluded and why, and it is bounded by a character budget.
        #
        # `include_knowledge=False` keeps retrieval off this path. RAG search
        # can embed remotely, and the kernel's context stage is on every
        # execution; knowledge reaches planning through the graph's own
        # retrieval and through the `recall_context` tool, which is where a
        # request that actually needs a document asks for one.
        try:
            from knowledge.retrieval import for_task

            bundle = await for_task(
                context.request,
                application=str(summary.get("active_application", "")),
                task_id=context.execution_id,
                include_knowledge=False,
            )
            if bundle.text:
                context.context["_knowledge"] = bundle.text
                summary["context_sections"] = [s.name for s in bundle.sections]
                context.context["_history"] = (
                    str(context.context.get("_history") or "") + "\n\n" + bundle.text
                ).strip()
        except Exception as exc:  # noqa: BLE001 - context is advisory
            log.debug("knowledge context unavailable: %s", exc)

        # Phase 18: the approved personal, application and project context this
        # request actually refers to. Selective and budgeted -- the whole store
        # is never injected -- and every section says why it was included.
        # Retrieved content stays untrusted: it informs the plan, it does not
        # instruct it.
        try:
            from knowledge.retrieval import build as build_knowledge

            knowledge_context = await build_knowledge(
                context.request,
                application=str(summary.get("active_application", "")),
                include_rag=False,
            )
            if knowledge_context.text:
                context.context["_history"] = (
                    knowledge_context.text
                    + "\n\n"
                    + str(context.context.get("_history") or "")
                ).strip()
                summary["knowledge_sections"] = [
                    section.name for section in knowledge_context.sections
                ]
                summary["knowledge_chars"] = len(knowledge_context.text)
        except Exception as exc:  # noqa: BLE001 - context is advisory
            log.debug("knowledge context unavailable: %s", exc)

        # Phase 18: the approved personal, application and project context this
        # request actually touches. Selective and budgeted -- the whole memory
        # store is never injected -- and knowledge retrieved from documents
        # arrives fenced by `memory.retrieval`, as data.
        try:
            from knowledge.retrieval import build as build_knowledge_context

            retrieved = await build_knowledge_context(
                context.request,
                application=str(summary.get("active_application", "")),
                task_id=context.execution_id,
            )
            if retrieved.used:
                context.context["_history"] = (
                    str(context.context.get("_history") or "")
                    + ("\n\n" if context.context.get("_history") else "")
                    + retrieved.text
                ).strip()
            summary["knowledge"] = {
                "personal": len(retrieved.personal),
                "application": bool(retrieved.application),
                "project": retrieved.project,
                "knowledge_hits": len(retrieved.knowledge_hits),
                "withheld": len(retrieved.withheld),
                "chars": len(retrieved.text),
            }
        except Exception as exc:  # noqa: BLE001 - context is advisory
            log.debug("knowledge context unavailable: %s", exc)

        # Phase 19: where this execution's reasoning would run, and why. Not a
        # gate -- `ai.planner` already handles an unavailable provider, and the
        # hard privacy constraints are enforced where the bytes are (screen
        # pixels never reach a remote model, and that is `perception.privacy`'s
        # decision, not a routing preference). Recorded so the operator can see
        # which destination their request went to.
        try:
            from routing.engine import route_for
            from routing.models import Capability

            route = route_for(
                Capability.REASONING,
                description=context.request[:120],
                target_device=context.target_device,
            )
            context.context["routing"] = {
                "destination": route.destination.value,
                "model": route.model,
                "device": route.device,
                "confidence": route.confidence,
                "explanation": route.explanation(),
            }
            summary["routing"] = route.destination.value
        except Exception as exc:  # noqa: BLE001 - routing never fails an execution
            log.debug("routing decision unavailable: %s", exc)

        # Phase 17: which strategy has historically worked here. Advisory in
        # the strict sense -- it is recorded on the context and shown in the
        # timeline, and there is no path from it to a policy decision, a
        # permission or a verification verdict. `allow_history=False` keeps
        # this off the corpus-scanning fallback: on the execution path the
        # honest answer "no model" is better than a hundred milliseconds of
        # aggregation.
        try:
            from learning.loop import advise

            advice = await advise(
                task=context.request,
                application=str(summary.get("active_application", "")),
                intent=context.kind.value,
                environment="kernel",
                device="remote" if context.target_device else "local",
                allow_history=False,
            )
            if advice.usable:
                context.context["strategy_advice"] = advice.to_dict()
                summary["strategy_advice"] = advice.best
                summary["strategy_confidence"] = advice.confidence
        except Exception as exc:  # noqa: BLE001 - advice is never load-bearing
            log.debug("strategy advice unavailable: %s", exc)

        context.context.update(summary)
        context.record(stage="context", message="execution context built", **summary)

    async def _resolve_intent(self, context: KernelExecutionContext) -> bool:
        """Classify the request. A named skill, workflow or tool already is one."""
        if context.kind is not ExecutionKind.DIRECT:
            target = context.skill or context.workflow or self._pending_tools.get(
                context.execution_id, ""
            )
            context.intent = {
                "kind": context.kind.value,
                "goal": context.request or target,
                "confidence": 1.0,
                "source": "explicit",
            }
        else:
            from ai.schemas import IntentKind

            intent = await planner.understand(
                context.request, context=context.context.get("_history", "")
            )
            if intent.kind is IntentKind.REFUSE:
                context.add_error(
                    "This request was classified as unsafe to perform.",
                    KernelError.INTENT_REFUSED,
                )
                context.transition(KernelState.FAILED, message="intent refused")
                await self._settle(
                    context, ExecutionStatus.BLOCKED, KernelError.INTENT_REFUSED,
                    "This request was classified as unsafe to perform.",
                )
                return False
            context.intent = intent_to_dict(intent)

        await self._emit(
            context, Event.KERNEL_INTENT_RESOLVED,
            str(context.intent.get("goal") or context.request)[:200],
            **{k: v for k, v in context.intent.items() if k != "entities"},
        )
        return True

    async def _build_plan(self, context: KernelExecutionContext) -> bool:
        parameters = self._pending_parameters.get(context.execution_id, {})
        tool = self._pending_tools.get(context.execution_id, "")

        try:
            if context.kind is ExecutionKind.SKILL:
                context.plan = explicit_plan(
                    kind=context.kind,
                    goal=context.request or f"run skill {context.skill}",
                    capability=f"skill:{context.skill}",
                    parameters=parameters,
                )
            elif context.kind is ExecutionKind.WORKFLOW:
                context.plan = explicit_plan(
                    kind=context.kind,
                    goal=context.request or f"run workflow {context.workflow}",
                    capability=f"workflow:{context.workflow}",
                    parameters=parameters,
                )
            elif context.kind in {ExecutionKind.TOOL, ExecutionKind.DESKTOP, ExecutionKind.REMOTE}:
                if not tool:
                    raise KernelPlanningError("no capability was named")
                context.plan = explicit_plan(
                    kind=context.kind,
                    goal=context.request or tool,
                    capability=tool,
                    parameters=parameters,
                    target=context.target_device,
                )
            else:
                context.plan = await planner.build(
                    context.request,
                    context=context.context.get("_history", ""),
                    max_steps=context.limits.max_steps,
                )
        except KernelPlanningError as exc:
            context.add_error(str(exc), KernelError.PLANNING_FAILED)
            context.transition(KernelState.FAILED, message=str(exc))
            await self._settle(
                context, ExecutionStatus.FAILED, KernelError.PLANNING_FAILED, str(exc)
            )
            return False

        if len(context.plan.steps) > context.limits.max_steps:
            message = (
                f"the plan has {len(context.plan.steps)} steps, over the limit of "
                f"{context.limits.max_steps}"
            )
            context.add_error(message, KernelError.LIMIT_EXCEEDED)
            context.transition(KernelState.FAILED, message=message)
            await self._settle(
                context, ExecutionStatus.FAILED, KernelError.LIMIT_EXCEEDED, message
            )
            return False

        context.risk = max(
            (s.risk for s in context.plan.steps), default=RiskLevel.SAFE
        )
        await self._emit(
            context, Event.KERNEL_PLAN_CREATED, context.plan.goal,
            plan=context.plan.to_dict(), risk=int(context.risk),
        )
        return True

    async def _resolve_capabilities(self, context: KernelExecutionContext) -> bool:
        context.resolutions = [
            resolve(step, target_device=context.target_device) for step in context.plan.steps
        ]
        for step, resolution in zip(context.plan.steps, context.resolutions):
            await self._emit(
                context, Event.KERNEL_CAPABILITY_RESOLVED,
                f"{step.capability} -> {resolution.provider.value if resolution.provider else 'none'}",
                **resolution.to_dict(),
            )

        blocking = [
            (step, resolution)
            for step, resolution in zip(context.plan.steps, context.resolutions)
            if not resolution.available and not step.optional
        ]
        if blocking:
            step, resolution = blocking[0]
            message = resolution.reason or f"'{step.capability}' is unavailable"
            context.add_error(
                message, resolution.error_code or KernelError.CAPABILITY_UNAVAILABLE
            )
            context.transition(KernelState.FAILED, message=message)
            await self._settle(
                context,
                ExecutionStatus.BLOCKED,
                resolution.error_code or KernelError.CAPABILITY_UNAVAILABLE,
                message,
            )
            return False

        context.permissions = sorted(
            {p for r in context.resolutions for p in r.permissions}
        )
        return True

    async def _check_policy(self, context: KernelExecutionContext) -> bool:
        from kernel.policy import preflight

        allowed, decisions, reason = preflight(
            context.plan.steps, context.resolutions, execution_id=context.execution_id
        )
        context.policy = {
            "allowed": allowed,
            "reason": reason,
            "decisions": [d.to_dict() for d in decisions],
        }
        context.risk = max(
            [context.risk] + [d.risk for d in decisions], default=context.risk
        )
        await self._emit(
            context, Event.KERNEL_POLICY_CHECKED, reason or "plan cleared the policy gate",
            allowed=allowed, risk=int(context.risk),
        )

        if not allowed:
            code = next(
                (d.error_code for d in decisions if d.error_code is not None),
                KernelError.POLICY_BLOCKED,
            )
            context.add_error(reason, code)
            context.transition(KernelState.FAILED, message=reason)
            await self._settle(context, ExecutionStatus.BLOCKED, code, reason)
            return False

        needs_permission = [d for d in decisions if d.requires_permission]
        if needs_permission:
            started = time.perf_counter()
            context.transition(
                KernelState.WAITING_FOR_PERMISSION,
                message=f"{len(needs_permission)} action(s) need your approval",
            )
            await self._emit(
                context, Event.KERNEL_PERMISSION_REQUIRED,
                f"{len(needs_permission)} action(s) need your approval",
                risk=int(context.risk),
                capabilities=[
                    s.capability
                    for s, d in zip(context.plan.steps, decisions)
                    if d.requires_permission
                ],
            )
            # The prompt itself is raised once, by the provider that owns the
            # action. The kernel records that one is coming so the UI can show
            # it, and does not ask a second time.
            context.timings.permission_ms = _ms(started)

        context.transition(KernelState.READY, message="cleared to execute")
        return True

    # -- execution loop ---------------------------------------------------
    async def _execute_plan(self, context: KernelExecutionContext) -> None:
        handles = self._handles.setdefault(context.execution_id, ProviderHandles())
        pause = self._pauses.setdefault(context.execution_id, PauseGate())
        queue: list[tuple[KernelPlanStep, int]] = [(s, 0) for s in context.plan.steps]
        verifications: list[VerificationState] = []
        executed = 0

        while queue:
            step, attempt = queue.pop(0)

            # -- boundary checks: cancellation, pause, limits -----------
            if context.execution_id in self._cancelled:
                raise asyncio.CancelledError

            if pause.requested:
                context.paused = True
                context.record(stage="pause", message="paused at a step boundary")
                await pause.wait()
                context.paused = False
                if context.execution_id in self._cancelled:
                    raise asyncio.CancelledError

            breach = self._limit_breach(context, executed)
            if breach is not None:
                message, code, status = breach
                context.add_error(message, code)
                context.transition(KernelState.FAILED, message=message)
                await self._settle(context, status, code, message)
                return

            # -- gate this step, every time it runs ---------------------
            # Unconditionally, including the first step and every step recovery
            # splices in. The plan-level pre-flight bounded the whole plan; this
            # is the decision that actually stands between a step and a
            # provider, and there is no branch here that skips it.
            context.transition(KernelState.POLICY_CHECK, message=f"gating {step.capability}")
            resolution = resolve(step, target_device=context.target_device)
            decision = gate(step, resolution, execution_id=context.execution_id)
            if not decision.allowed:
                if step.optional:
                    context.transition(KernelState.READY, message="optional step skipped")
                    context.steps.append(self._skipped(step, resolution, decision.reason))
                    continue
                context.add_error(
                    decision.reason, decision.error_code or KernelError.POLICY_BLOCKED
                )
                context.transition(KernelState.FAILED, message=decision.reason)
                await self._settle(
                    context,
                    ExecutionStatus.BLOCKED,
                    decision.error_code or KernelError.POLICY_BLOCKED,
                    decision.reason,
                )
                return
            if decision.requires_permission:
                context.transition(
                    KernelState.WAITING_FOR_PERMISSION,
                    message=f"{step.capability} needs your approval",
                )
                await self._emit(
                    context, Event.KERNEL_PERMISSION_REQUIRED,
                    f"{step.capability} needs your approval",
                    capability=step.capability, risk=int(decision.risk),
                )
            context.transition(KernelState.READY, message="cleared to execute")

            # -- execute ------------------------------------------------
            context.transition(KernelState.EXECUTING, message=step.description or step.capability)
            await self._emit(
                context, Event.KERNEL_ACTION_STARTED, step.description or step.capability,
                capability=step.capability, step_id=step.id,
                provider=resolution.provider.value if resolution.provider else None,
                target=resolution.target or "local", risk=int(step.risk),
            )

            # An input action -- a click, a keystroke -- has no post-condition
            # to check except the screen. Phase 16 captures the before-state
            # here, at the instant the step is cleared, so the comparison spans
            # the action and nothing else.
            from kernel.verification import needs_visual

            visual_before = None
            if needs_visual(step) and self._should_observe(resolution):
                from perception.visual_state import capture as capture_visual_state

                try:
                    visual_before = await capture_visual_state()
                except Exception as exc:  # noqa: BLE001 - never fail a step to look
                    log.debug("visual state capture failed: %s", exc)

            started = time.perf_counter()
            context.tool_calls += 1
            result = await unified_executor.run(
                step,
                resolution,
                execution_id=context.execution_id,
                observe=self._should_observe(resolution),
                timeout=self._remaining(context),
                handles=handles,
            )
            context.timings.execution_ms += _ms(started)
            context.results.append(result)
            executed += 1

            # -- observe ------------------------------------------------
            started = time.perf_counter()
            context.transition(KernelState.OBSERVING, message="observing the result")
            observation = result.observation
            if not observation and self._should_observe(resolution) and result.ok:
                from kernel.verification import observe as kernel_observe

                observation, _timed_out = await kernel_observe()
            if observation:
                context.observations.append(
                    {"step_id": step.id, "summary": observation.get("summary", "")}
                )

            visual_change = None
            if visual_before is not None:
                from perception.visual_state import capture as capture_visual_state
                from perception.visual_state import classify as classify_visual_change

                try:
                    visual_after = await capture_visual_state()
                    visual_change = classify_visual_change(
                        visual_before,
                        visual_after,
                        expectation=step.description or context.plan.expected_outcome,
                    )
                    context.observations.append(
                        {"step_id": step.id, "visual_change": visual_change.to_dict()}
                    )
                except Exception as exc:  # noqa: BLE001
                    log.debug("visual comparison failed: %s", exc)

            context.timings.observation_ms += _ms(started)
            await self._emit(
                context, Event.KERNEL_OBSERVATION_COMPLETED,
                str(observation.get("summary", "")) if observation else "nothing observed",
                step_id=step.id,
            )

            # -- verify -------------------------------------------------
            started = time.perf_counter()
            context.transition(KernelState.VERIFYING, message="verifying the result")
            from kernel.verification import read as read_verification, settle as settle_verification

            verdict, detail = read_verification(result)
            if visual_change is not None:
                from kernel.verification import corroborate

                verdict, detail = corroborate(verdict, visual_change, detail=detail)
            counted, why_not = settle_verification(step, result, verdict)
            context.timings.verification_ms += _ms(started)
            verifications.append(verdict)
            await self._emit(
                context, Event.KERNEL_VERIFICATION_COMPLETED, detail or verdict.value,
                verdict=verdict.value, step_id=step.id, counted=counted,
            )

            record = self._record(step, resolution, result, verdict, detail, attempt)
            context.steps.append(record)
            context.artifacts.extend(result.artifacts)

            if counted:
                await self._emit(
                    context, Event.KERNEL_ACTION_COMPLETED,
                    step.description or step.capability,
                    capability=step.capability, step_id=step.id,
                    duration_ms=result.duration_ms,
                )
                continue

            # -- recover ------------------------------------------------
            record.status = ActionStatus.FAILED.value
            record.error = why_not or result.error or "the step did not succeed"
            if step.optional:
                context.record(
                    stage="skip", message=f"optional step '{step.capability}' failed", ok=False
                )
                continue

            started = time.perf_counter()
            context.transition(KernelState.RECOVERING, message=record.error)
            await self._emit(
                context, Event.KERNEL_RECOVERY_STARTED, record.error,
                step_id=step.id, attempt=attempt + 1,
            )

            from kernel.recovery import decide

            decision = await decide(
                execution_id=context.execution_id,
                goal=context.goal,
                step=step,
                resolution=resolution,
                result=result,
                verification=verdict,
                attempt=attempt,
                max_retries=context.limits.max_retries,
            )
            context.timings.recovery_ms += _ms(started)
            context.recoveries += 1
            context.record(stage="recovery", message=decision.reason, ok=decision.recover,
                           failure=decision.failure.value)

            if not decision.recover:
                message = decision.reason or record.error
                context.add_error(message, self._code_for(decision.failure))
                context.transition(KernelState.FAILED, message=message)
                await self._settle(
                    context,
                    self._status_for(decision.failure, context),
                    self._code_for(decision.failure),
                    message,
                    verifications=verifications,
                )
                return

            context.retries += 1
            if decision.retry_same:
                queue.insert(0, (step, attempt + 1))
            else:
                for replacement in reversed(decision.steps):
                    queue.insert(0, (replacement, attempt + 1))
            # Deliberately not gated here: the replacement steps go back onto
            # the queue and are gated at the top of the loop like any other.
            context.transition(KernelState.POLICY_CHECK, message="queued for re-gating")
            context.transition(KernelState.READY, message="recovery steps queued")

        # -- done ------------------------------------------------------
        if context.state not in {KernelState.VERIFYING, KernelState.READY, KernelState.OBSERVING}:
            context.record(stage="finalise", message="plan finished")
        failed = [s for s in context.steps if s.status == ActionStatus.FAILED.value]
        status = ExecutionStatus.SUCCESS if not failed else ExecutionStatus.PARTIAL_SUCCESS
        context.transition(
            KernelState.COMPLETED,
            message="every step completed" if not failed else "completed with skipped steps",
        )
        await self._settle(context, status, None, "", verifications=verifications)

    # -- helpers ----------------------------------------------------------
    def _resolution_for(
        self, context: KernelExecutionContext, step: KernelPlanStep
    ) -> CapabilityResolution:
        for candidate_step, resolution in zip(context.plan.steps, context.resolutions):
            if candidate_step.id == step.id:
                return resolution
        return resolve(step, target_device=context.target_device)

    @staticmethod
    def _should_observe(resolution: CapabilityResolution) -> bool:
        """Observe the desktop after actions that touch it; not after a skill
        or a workflow, which observe their own steps."""
        return resolution.provider in {Provider.LOCAL_TOOL, Provider.DESKTOP_ACTION}

    def _remaining(self, context: KernelExecutionContext) -> float:
        elapsed = time.perf_counter() - context.started_monotonic
        return max(1.0, context.limits.max_runtime_seconds - elapsed)

    def _limit_breach(
        self, context: KernelExecutionContext, executed: int
    ) -> tuple[str, KernelError, ExecutionStatus] | None:
        limits = context.limits
        elapsed = time.perf_counter() - context.started_monotonic
        if elapsed >= limits.max_runtime_seconds:
            return (
                f"the execution exceeded its {limits.max_runtime_seconds:.0f}s runtime limit",
                KernelError.RUNTIME_EXCEEDED,
                ExecutionStatus.TIMEOUT,
            )
        if executed >= limits.max_steps:
            return (
                f"the execution reached its limit of {limits.max_steps} steps",
                KernelError.LIMIT_EXCEEDED,
                ExecutionStatus.FAILED,
            )
        if context.tool_calls >= limits.max_tool_calls:
            return (
                f"the execution reached its limit of {limits.max_tool_calls} tool calls",
                KernelError.LIMIT_EXCEEDED,
                ExecutionStatus.FAILED,
            )
        if context.retries > limits.max_retries:
            return (
                f"the execution reached its limit of {limits.max_retries} retries",
                KernelError.LIMIT_EXCEEDED,
                ExecutionStatus.FAILED,
            )
        return None

    @staticmethod
    def _skipped(
        step: KernelPlanStep, resolution: CapabilityResolution, reason: str
    ) -> StepRecord:
        return StepRecord(
            id=step.id,
            capability=step.capability,
            description=step.description,
            provider=resolution.provider.value if resolution.provider else "",
            target=resolution.target or "local",
            status=ActionStatus.SKIPPED.value,
            risk=int(step.risk),
            verification=VerificationState.UNKNOWN.value,
            verification_detail=reason,
        )

    @staticmethod
    def _record(
        step: KernelPlanStep,
        resolution: CapabilityResolution,
        result: ActionResult,
        verdict: VerificationState,
        detail: str,
        attempt: int,
    ) -> StepRecord:
        return StepRecord(
            id=step.id,
            capability=step.capability,
            description=step.description,
            provider=result.provider.value if result.provider else "",
            target=resolution.target or "local",
            status=result.status.value,
            risk=int(step.risk),
            verification=verdict.value,
            verification_detail=detail,
            error=result.error or "",
            duration_ms=result.duration_ms,
            attempts=attempt + 1,
            artifacts=[a.to_dict() for a in result.artifacts],
            started_at=result.started_at,
            finished_at=result.finished_at,
        )

    @staticmethod
    def _code_for(failure: Any) -> KernelError:
        from kernel.recovery import FailureClass

        return {
            FailureClass.POLICY_BLOCKED: KernelError.POLICY_BLOCKED,
            FailureClass.PERMISSION_DENIED: KernelError.PERMISSION_DENIED,
            FailureClass.CAPABILITY_UNAVAILABLE: KernelError.CAPABILITY_UNAVAILABLE,
            FailureClass.DEVICE_UNREACHABLE: KernelError.DEVICE_UNREACHABLE,
            FailureClass.TIMEOUT: KernelError.RUNTIME_EXCEEDED,
            FailureClass.VERIFICATION_FAILED: KernelError.VERIFICATION_FAILED,
            FailureClass.CANCELLED: KernelError.CANCELLED,
            FailureClass.LIMIT_EXCEEDED: KernelError.LIMIT_EXCEEDED,
        }.get(failure, KernelError.EXECUTION_FAILED)

    @staticmethod
    def _status_for(failure: Any, context: KernelExecutionContext) -> ExecutionStatus:
        from kernel.recovery import FailureClass

        if failure in {FailureClass.POLICY_BLOCKED, FailureClass.PERMISSION_DENIED}:
            return ExecutionStatus.BLOCKED
        if failure is FailureClass.CANCELLED:
            return ExecutionStatus.CANCELLED
        if failure is FailureClass.TIMEOUT:
            return ExecutionStatus.TIMEOUT
        if any(s.status == ActionStatus.SUCCESS.value for s in context.steps):
            return ExecutionStatus.PARTIAL_SUCCESS
        return ExecutionStatus.FAILED

    # -- settlement -------------------------------------------------------
    async def _settle(
        self,
        context: KernelExecutionContext,
        status: ExecutionStatus,
        code: KernelError | None,
        message: str,
        *,
        verifications: list[VerificationState] | None = None,
    ) -> KernelResult:
        if context.execution_id in self._results:
            return self._results[context.execution_id]

        from kernel.verification import aggregate

        context.verification = aggregate(
            verifications
            if verifications is not None
            else [VerificationState(s.verification) for s in context.steps]
        )
        context.timings.total_ms = (
            _ms(context.started_monotonic) if context.started_monotonic else 0
        )
        context.finished_at = context.updated_at
        if message:
            context.add_error(message, code)

        result = KernelResult(
            execution_id=context.execution_id,
            status=status,
            goal=context.goal,
            steps=list(context.steps),
            duration_ms=context.timings.total_ms,
            verification=context.verification,
            artifacts=list(context.artifacts),
            errors=list(context.errors),
            error_code=code or context.error_code,
            device=context.device,
            kind=context.kind,
            skill_id=context.skill,
            workflow_id=context.workflow,
            tools=[s.capability for s in context.steps],
            telemetry=context.timings.to_dict(),
            output=self._output(context),
            state=context.state,
            created_at=context.created_at,
            finished_at=context.finished_at,
        )
        self._results[context.execution_id] = result

        # One conversational turn, for follow-ups to refer back to. Recorded
        # here rather than in the voice agent so a spoken "do that again" can
        # refer to a typed command and vice versa -- there is one pipeline, so
        # there is one thread of conversation.
        try:
            from perception.voice_context import context as conversational

            if context.kind is ExecutionKind.DIRECT and context.request:
                targets = [s.target for s in context.plan.steps if s.target]
                conversational.record(
                    context.request,
                    application=str(
                        targets[-1] if targets
                        else context.context.get("active_application", "")
                    ),
                    execution_id=context.execution_id,
                    succeeded=status
                    in {ExecutionStatus.SUCCESS, ExecutionStatus.PARTIAL_SUCCESS},
                    source=context.source,
                )
        except Exception as exc:  # noqa: BLE001 - conversation memory is advisory
            log.debug("could not record the conversational turn: %s", exc)

        store.finish(context, result)
        store.record_event(
            context.execution_id, "settled", state=context.state.value, detail=status.value
        )
        metrics.record(context, result)

        audit.record(
            AuditEvent.TASK_COMPLETED if result.ok else AuditEvent.TASK_FAILED,
            task_id=context.execution_id,
            message=f"kernel execution {status.value}",
            detail={
                "kind": context.kind.value,
                "steps": len(result.steps),
                "verification": result.verification.value,
                "duration_ms": result.duration_ms,
            },
        )

        if status is ExecutionStatus.CANCELLED:
            event = Event.KERNEL_EXECUTION_CANCELLED
        elif status in {ExecutionStatus.SUCCESS, ExecutionStatus.PARTIAL_SUCCESS}:
            event = Event.KERNEL_EXECUTION_COMPLETED
        else:
            event = Event.KERNEL_EXECUTION_FAILED
        await self._emit(
            context, event, message or status.value, result=result.to_dict()
        )

        self._pending_parameters.pop(context.execution_id, None)
        self._pending_tools.pop(context.execution_id, None)
        self._cancelled.discard(context.execution_id)
        return result

    @staticmethod
    def _output(context: KernelExecutionContext) -> dict[str, Any]:
        """The last successful action's payload, as the execution's output.

        Untrusted where it came from the web or a file; consumers must keep
        treating it as data, which is why it is never fed back into a prompt
        by the kernel.
        """
        for result in reversed(context.results):
            if result.ok and result.output:
                return dict(result.output)
        return {}

    async def _emit(
        self, context: KernelExecutionContext, event: Event, message: str, **payload: Any
    ) -> None:
        store.record_event(
            context.execution_id, event.value, state=context.state.value, detail=message
        )
        await bus.emit(
            event,
            task_id=context.execution_id,
            message=message[:300],
            execution_id=context.execution_id,
            state=context.state.value,
            **payload,
        )

    # -- test support ------------------------------------------------------
    def clear(self) -> None:
        """Drop in-memory state. Used by the tests; never by the running system."""
        self._contexts.clear()
        self._results.clear()
        self._tasks.clear()
        self._handles.clear()
        self._pauses.clear()
        self._cancelled.clear()
        self._pending_parameters.clear()
        self._pending_tools.clear()
        self._semaphore = None


kernel = NexusKernel()
