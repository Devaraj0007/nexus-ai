"""The agent contract, and the one implementation almost every agent needs.

`ToolAgent` runs an assignment by handing it to `agent.executor` — the same
executor the single-agent runtime uses. That is not a convenience; it is the
security property. The policy engine, permission broker, hijack check, verifier
and audit log all sit inside the executor, so an action issued by a specialist
is indistinguishable from one issued by the plain runtime, and no specialist can
acquire a shortcut by being written differently.

Limits are per phase 8.7 and enforced here rather than trusted to the agent:
domain membership, wall-clock timeout, retries, and a cap on assignments per
task. An agent that ignores its own limits is the runaway the phase warns about.
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Any

from agents.messages import AgentResult, AgentStatus, Assignment
from ai.schemas import PlanStep
from automation.registry import registry
from security.audit import AuditEvent, audit

log = logging.getLogger("nexus.agents")


class Agent(ABC):
    """A bounded specialist."""

    name: str = "agent"
    description: str = ""
    #: Tool names this agent may run. Empty means "any registered tool", which
    #: only the generalist is allowed to be.
    tools: frozenset[str] = frozenset()
    #: Per-assignment wall clock.
    timeout_seconds: float = 90.0
    #: Retries of the same assignment before handing back to the orchestrator.
    max_retries: int = 1
    #: Assignments this agent will accept for one task before refusing more.
    max_assignments: int = 25

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def owns(self, tool: str) -> bool:
        return bool(self.tools) and tool in self.tools

    def reset(self, task_id: str = "") -> None:
        if task_id:
            self._counts.pop(task_id, None)
        else:
            self._counts.clear()

    def _count(self, task_id: str) -> int:
        return self._counts.get(task_id, 0)

    @abstractmethod
    async def handle(self, assignment: Assignment) -> AgentResult: ...


class ToolAgent(Agent):
    """Runs assignments in its domain through the central executor."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        tools: frozenset[str] | set[str],
        timeout_seconds: float = 90.0,
        max_retries: int = 1,
        max_assignments: int = 25,
    ) -> None:
        super().__init__()
        self.name = name
        self.description = description
        self.tools = frozenset(tools)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_assignments = max_assignments

    async def handle(self, assignment: Assignment) -> AgentResult:
        started = time.perf_counter()

        if not self.owns(assignment.tool):
            return AgentResult(
                agent=self.name,
                status=AgentStatus.REFUSED,
                error=f"{assignment.tool} is not in {self.name}'s domain",
            )

        if not registry.has(assignment.tool):
            return AgentResult(
                agent=self.name,
                status=AgentStatus.REFUSED,
                error=f"{assignment.tool} is not a registered tool",
            )

        used = self._count(assignment.task_id)
        if used >= self.max_assignments:
            return AgentResult(
                agent=self.name,
                status=AgentStatus.REFUSED,
                error=(
                    f"{self.name} has already run {used} assignments for this task; "
                    "refusing more to avoid a runaway"
                ),
            )
        self._counts[assignment.task_id] = used + 1

        step = PlanStep(
            tool=assignment.tool,
            parameters=assignment.parameters,
            description=assignment.description,
            expectation=assignment.expectation,
            optional=assignment.optional,
        )

        attempts = 0
        last_error = ""
        for attempt in range(1, self.max_retries + 2):
            attempts = attempt
            try:
                outcome = await asyncio.wait_for(
                    self._execute(step, assignment.task_id), timeout=self.timeout_seconds
                )
            except asyncio.TimeoutError:
                last_error = f"{assignment.tool} exceeded {self.timeout_seconds:.0f}s"
                audit.record(
                    AuditEvent.ACTION_FAILED,
                    task_id=assignment.task_id,
                    message=f"{self.name}: {last_error}",
                    detail={"agent": self.name, "tool": assignment.tool},
                )
                return AgentResult(
                    agent=self.name,
                    status=AgentStatus.TIMEOUT,
                    error=last_error,
                    attempts=attempts,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )

            if outcome.success:
                return AgentResult(
                    agent=self.name,
                    status=AgentStatus.OK,
                    summary=str(outcome.result.get("message", "")),
                    data=outcome.result.get("data") or {},
                    evidence=outcome.result.get("evidence"),
                    attempts=attempts,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )

            last_error = outcome.error or "the step failed"

            # A refusal is not a transient fault. Retrying a policy block or a
            # denied permission is how an agent would grind against the security
            # layer, so those hand back immediately.
            if outcome.policy_blocked or outcome.permission_denied:
                return AgentResult(
                    agent=self.name,
                    status=AgentStatus.REFUSED,
                    error=last_error,
                    attempts=attempts,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )

        return AgentResult(
            agent=self.name,
            status=AgentStatus.FAILED,
            error=last_error,
            attempts=attempts,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )

    async def _execute(self, step: PlanStep, task_id: str) -> Any:
        """The single point where a specialist reaches the machine."""
        from agent.executor import executor

        return await executor.run(step, task_id=task_id)
