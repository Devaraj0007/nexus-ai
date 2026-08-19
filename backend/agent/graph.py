"""LangGraph assembly and the task runtime.

    START → understand → plan → validate ─┐
                                          ↓
                            ┌──────── select_tool ◄────────┐
                            │             ↓                │
                            │       execute_action         │
                            │             ↓                │
                            │      (decide) ──► recover ───┘
                            ↓             │
                        finalise ◄────────┘
                            ↓
                           END

The loop is bounded three ways: max steps per plan, max recovery attempts per
step, and a hard cap on total graph iterations.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langgraph.graph import END, START, StateGraph

from agent import nodes
from agent.checkpoint import checkpoints
from agent.events import Event, bus
from agent.queue import Priority, QueueState, queue as task_queue
from agent.state import AgentState, StepRecord, TaskRecord, TaskStatus
from app.config import settings
from memory.conversation import conversation
from memory.task_history import task_history
from security.audit import AuditEvent, audit
from security.permissions import permission_broker

log = logging.getLogger("nexus.graph")


def build_graph() -> Any:
    graph = StateGraph(AgentState)

    graph.add_node("understand_intent", nodes.understand_intent)
    graph.add_node("create_plan", nodes.create_plan)
    graph.add_node("validate_plan", nodes.validate_plan)
    graph.add_node("select_tool", nodes.select_tool)
    graph.add_node("execute_action", nodes.execute_action)
    graph.add_node("recover", nodes.recover)
    graph.add_node("finalise", nodes.finalise)

    graph.add_edge(START, "understand_intent")
    graph.add_edge("understand_intent", "create_plan")
    graph.add_edge("create_plan", "validate_plan")

    graph.add_conditional_edges(
        "validate_plan",
        nodes.route_after_plan,
        {"select_tool": "select_tool", "finalise": "finalise"},
    )
    graph.add_conditional_edges(
        "select_tool",
        nodes.route_after_select,
        {"execute_action": "execute_action", "finalise": "finalise"},
    )
    graph.add_conditional_edges(
        "execute_action",
        nodes.route_after_execute,
        {"select_tool": "select_tool", "recover": "recover", "finalise": "finalise"},
    )
    graph.add_conditional_edges(
        "recover",
        nodes.route_after_recover,
        {"select_tool": "select_tool", "finalise": "finalise"},
    )
    graph.add_edge("finalise", END)

    return graph.compile()


class AgentRuntime:
    """Owns running tasks, cancellation and the task record mirror."""

    def __init__(self) -> None:
        self._graph = build_graph()
        self._tasks: dict[str, TaskRecord] = {}
        self._running: dict[str, asyncio.Task[Any]] = {}
        self._cancelled: set[str] = set()
        #: Resolved when a task reaches a terminal state, so callers can await
        #: a specific task without knowing where it sits in the queue.
        self._finished: dict[str, asyncio.Future[TaskRecord]] = {}
        self._worker: asyncio.Task[Any] | None = None
        nodes.set_cancel_check(self.is_cancelled)

    # -- lifecycle -------------------------------------------------------
    def is_cancelled(self, task_id: str) -> bool:
        return task_id in self._cancelled

    @property
    def active_task_id(self) -> str | None:
        for task_id, handle in self._running.items():
            if not handle.done():
                return task_id
        return None

    def get(self, task_id: str) -> TaskRecord | None:
        return self._tasks.get(task_id) or task_history.get(task_id)

    def list_tasks(self, limit: int = 50) -> list[dict[str, Any]]:
        live = [t.to_dict(include_steps=False) for t in self._tasks.values()]
        stored = task_history.list(limit=limit)
        seen = {t["task_id"] for t in live}
        merged = live + [t for t in stored if t["task_id"] not in seen]
        merged.sort(key=lambda t: t["created_at"], reverse=True)
        return merged[:limit]

    # -- execution --------------------------------------------------------
    async def submit(
        self,
        request: str,
        *,
        source: str = "text",
        priority: Priority | str | int = Priority.NORMAL,
    ) -> TaskRecord:
        """Accept a task and return immediately with its record.

        Accepted, not necessarily started: exactly one task drives the desktop
        at a time, so a request arriving while another runs is queued rather
        than refused. It runs when the machine is free, highest priority first.
        """
        entry = task_queue.submit(request, source=source, priority=priority)
        record = TaskRecord(
            task_id=entry.task_id,
            request=request,
            source=source,
            status=TaskStatus.QUEUED if self.active_task_id else TaskStatus.PENDING,
        )
        self._tasks[entry.task_id] = record
        self._finished[entry.task_id] = asyncio.get_running_loop().create_future()
        task_history.save(record)

        audit.record(
            AuditEvent.TASK_STARTED,
            task_id=entry.task_id,
            message=request[:200],
            detail={
                "source": source,
                "mode": settings.automation_mode.value,
                "priority": entry.priority.label,
                "queue_depth": task_queue.depth,
            },
        )

        if record.status is TaskStatus.QUEUED:
            await bus.emit(
                Event.STATUS_CHANGED,
                task_id=entry.task_id,
                message=f"queued behind {task_queue.depth - 1} task(s)",
                status=TaskStatus.QUEUED.value,
            )

        self._ensure_worker()
        return record

    def _ensure_worker(self) -> None:
        """Start the single consumer if it is not already draining the queue."""
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        """Run queued tasks one at a time until nothing is waiting."""
        while True:
            entry = task_queue.claim()
            if entry is None:
                return

            record = self._tasks.get(entry.task_id)
            if record is None or entry.task_id in self._cancelled:
                task_queue.finish(entry.task_id, state=QueueState.CANCELLED)
                self._settle(entry.task_id)
                continue

            handle = asyncio.create_task(self._run(record))
            self._running[entry.task_id] = handle
            try:
                await handle
            except asyncio.CancelledError:
                # The task was cancelled, not the queue. Keep draining.
                pass
            except Exception:  # noqa: BLE001 - _run already logged and recorded it
                pass
            finally:
                task_queue.finish(
                    entry.task_id,
                    state=(
                        QueueState.CANCELLED
                        if record.status is TaskStatus.CANCELLED
                        else QueueState.DONE
                    ),
                )
                self._settle(entry.task_id)

    def _settle(self, task_id: str) -> None:
        """Resolve anyone waiting on this task."""
        future = self._finished.pop(task_id, None)
        if future is not None and not future.done():
            record = self._tasks.get(task_id)
            if record is not None:
                future.set_result(record)
            else:
                future.cancel()

    async def wait_for(self, task_id: str, *, timeout: float | None = None) -> TaskRecord:
        """Wait for a specific task to reach a terminal state."""
        future = self._finished.get(task_id)
        if future is None:
            record = self._tasks.get(task_id)
            if record is None:
                raise KeyError(task_id)
            return record
        if timeout is None:
            return await asyncio.shield(future)
        return await asyncio.wait_for(asyncio.shield(future), timeout=timeout)

    async def run_sync(
        self,
        request: str,
        *,
        source: str = "text",
        priority: Priority | str | int = Priority.URGENT,
    ) -> TaskRecord:
        """Submit and wait (used by tests and the voice loop).

        Defaults to URGENT: a caller blocking on a result wants *this* task, not
        whatever happened to be queued ahead of it.
        """
        record = await self.submit(request, source=source, priority=priority)
        try:
            return await self.wait_for(record.task_id)
        except asyncio.CancelledError:
            return self._tasks[record.task_id]

    # -- queue control ------------------------------------------------------
    def queue_snapshot(self) -> list[dict[str, Any]]:
        return task_queue.inspect()

    def pause(self, task_id: str) -> bool:
        return task_queue.pause(task_id)

    def resume(self, task_id: str) -> bool:
        resumed = task_queue.resume(task_id)
        if resumed:
            self._ensure_worker()
        return resumed

    def prioritise(self, task_id: str, priority: Priority | str | int) -> bool:
        return task_queue.prioritise(task_id, priority)

    async def retry(self, task_id: str) -> TaskRecord | None:
        """Resubmit a finished task as a new one. The original is left intact —
        a retry is a second attempt, not a rewrite of what happened."""
        original = self._tasks.get(task_id) or task_history.get(task_id)
        if original is None:
            return None
        request = original.request if isinstance(original, TaskRecord) else original.get("request")
        source = original.source if isinstance(original, TaskRecord) else original.get("source", "text")
        if not request:
            return None
        return await self.submit(str(request), source=str(source), priority=Priority.HIGH)

    async def _run(self, record: TaskRecord) -> None:
        task_id = record.task_id
        initial: AgentState = {
            "task_id": task_id,
            "request": record.request,
            "step_index": 0,
            "completed_steps": [],
            "failed_steps": [],
            "external_content": [],
            "recovery_attempts": 0,
            "iterations": 0,
            "status": TaskStatus.PENDING.value,
        }

        try:
            final_state = await self._graph.ainvoke(
                initial,
                config={"recursion_limit": max(30, settings.max_graph_iterations * 3)},
            )
            self._apply(record, final_state)

        except asyncio.CancelledError:
            record.status = TaskStatus.CANCELLED
            record.error = "Task cancelled by the operator."
            record.touch()
            await bus.emit(
                Event.TASK_CANCELLED, task_id=task_id, message="Task cancelled", status="cancelled"
            )
            audit.record(AuditEvent.TASK_CANCELLED, task_id=task_id, message="cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - never let a task kill the server
            log.exception("task %s crashed", task_id)
            record.status = TaskStatus.FAILED
            record.error = f"{type(exc).__name__}: {exc}"[:400]
            record.touch()
            await bus.emit(
                Event.TASK_FAILED, task_id=task_id, message=record.error, status="failed"
            )
            audit.record(AuditEvent.TASK_FAILED, task_id=task_id, message=record.error)
        finally:
            record.finished_at = record.updated_at
            # The task reached a terminal state, so it did not crash: drop its
            # checkpoint before anything else, or the next startup will report a
            # completed task as interrupted.
            checkpoints.clear(task_id)
            task_history.save(record)
            # Keep the turn so the next request can resolve "it" / "the first
            # result". Never let a memory failure affect the task's outcome.
            try:
                conversation.record(record)
            except Exception:  # noqa: BLE001
                log.debug("conversation memory write failed", exc_info=True)

            # Phase 11 learning data. Records outcomes only — never tool
            # parameters, so nothing typed into a password field can reach it.
            try:
                await self._record_outcome(record)
            except Exception:  # noqa: BLE001 - telemetry must never affect a task
                log.debug("telemetry write failed", exc_info=True)

            self._cancelled.discard(task_id)
            self._running.pop(task_id, None)

    async def _record_outcome(self, record: TaskRecord) -> None:
        """Write one learning-dataset row for a finished task."""
        from agent.world_state import world
        from automation.screen import observer
        from intelligence.telemetry import learning_log, outcome_from_record

        # Prefer the cached snapshot, but do not settle for an empty answer:
        # measured live, the cache had expired for most fast-path tasks, so
        # every row recorded application="" and every strategy identifier
        # collapsed to `unknown_*` — a dataset that cannot distinguish Chrome
        # from Notepad is useless to the model it exists to train. The
        # foreground-window read is the cheap part of a snapshot (a window
        # query, not a process enumeration), so it is worth it once per task.
        snapshot = world.cached()
        application = snapshot.active_application if snapshot else ""
        if not application:
            try:
                window = await observer.active_window()
                application = window.process_name or ""
            except Exception:  # noqa: BLE001 - telemetry must never fail a task
                application = ""

        learning_log.record(outcome_from_record(record, application=application))

    def _apply(self, record: TaskRecord, state: dict[str, Any]) -> None:
        """Copy the graph's final state onto the task record."""
        record.intent = state.get("intent", {}) or {}
        record.plan = state.get("plan", []) or []
        record.error = state.get("error", "") or ""
        record.question = state.get("question", "") or ""
        record.final = state.get("final", {}) or {}
        record.budget = state.get("budget", {}) or {}
        record.validation = state.get("validation", {}) or {}
        record.goal_state = state.get("goal_state", {}) or {}
        record.evaluation = state.get("evaluation", {}) or {}
        record.recovery_attempts = int(state.get("recovery_attempts", 0) or 0)

        steps: list[StepRecord] = []
        for raw in list(state.get("completed_steps", [])) + list(state.get("failed_steps", [])):
            steps.append(
                StepRecord(
                    index=int(raw.get("index", 0)),
                    tool=str(raw.get("tool", "")),
                    parameters=raw.get("parameters", {}) or {},
                    description=str(raw.get("description", "")),
                    expectation=str(raw.get("expectation", "")),
                    success=bool(raw.get("success")),
                    message=str(raw.get("message", "")),
                    error=str(raw.get("error", "")),
                    evidence=raw.get("evidence"),
                    duration_ms=int(raw.get("duration_ms", 0) or 0),
                    risk_level=int(raw.get("risk_level", 0) or 0),
                    verification=raw.get("verification", {}) or {},
                    started_at=str(raw.get("started_at", "")),
                    finished_at=str(raw.get("finished_at", "")),
                    data=raw.get("data", {}) or {},
                )
            )
        steps.sort(key=lambda s: s.index)
        record.steps = steps
        record.risk_level = max((s.risk_level for s in steps), default=0)

        raw_status = state.get("status", TaskStatus.COMPLETED.value)
        try:
            record.status = TaskStatus(raw_status)
        except ValueError:
            record.status = TaskStatus.COMPLETED
        record.touch()

    # -- cancellation -------------------------------------------------------
    async def cancel(self, task_id: str) -> bool:
        """Stop a task, release pending permissions, and return to idle."""
        record = self._tasks.get(task_id)
        handle = self._running.get(task_id)
        if record is None and handle is None:
            return False

        self._cancelled.add(task_id)
        await permission_broker.cancel_task_requests(task_id)

        # A task that has not started yet is simply dropped from the queue;
        # there is no automation to unwind.
        task_queue.cancel(task_id)

        if handle is not None and not handle.done():
            handle.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(handle), timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

        if record is not None:
            record.status = TaskStatus.CANCELLED
            record.error = record.error or "Cancelled by the operator."
            record.touch()
            task_history.save(record)

        self._settle(task_id)
        await bus.emit(
            Event.TASK_CANCELLED, task_id=task_id, message="Task cancelled", status="cancelled"
        )
        return True

    async def cancel_all(self) -> int:
        """Cancel everything — running and merely waiting. Used by the emergency
        stop, where "queued" is not a safe place to leave work."""
        count = 0
        for entry in task_queue.pending():
            if await self.cancel(entry.task_id):
                count += 1
        for task_id in list(self._running):
            if await self.cancel(task_id):
                count += 1
        return count


runtime = AgentRuntime()
