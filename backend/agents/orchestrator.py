"""Routing work to specialists, and deciding what happens when one fails.

Three jobs, and a fourth it deliberately refuses.

**Route.** A tool belongs to exactly one domain, so routing is a lookup, not a
judgement call. An unroutable tool is refused rather than guessed at.

**Recover.** When a specialist fails, the orchestrator consults the strategy
ladder and reports the next viable approach. It does not invent a replacement
tool call — that is planning, and planning belongs to the planner, which is
reviewed, prompted and validated. An orchestrator that improvised its own steps
would be a second unvalidated planner sitting closer to the executor.

**Parallelise, rarely.** Phase 8.8 allows concurrency only where tasks cannot
interfere. On a single desktop with one foreground window and one browser
session, that is a narrow set: read-only, non-focus-dependent, non-browser
assignments. `can_parallelise` is conservative by construction, because the
failure mode is two agents fighting over focus while the user watches.

**Not: hold authority.** Every action still goes through `agent.executor`. The
orchestrator cannot grant a specialist anything the plain runtime would not have.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from agents.messages import AgentResult, AgentStatus, Assignment
from agents.specialists import load, specialist_for
from security.audit import AuditEvent, audit

log = logging.getLogger("nexus.orchestrator")


@dataclass
class DispatchReport:
    """The outcome of a batch of assignments."""

    results: list[AgentResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.success for r in self.results)

    @property
    def failures(self) -> list[AgentResult]:
        return [r for r in self.results if not r.success]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "results": [r.to_dict() for r in self.results],
            "agents_used": sorted({r.agent for r in self.results}),
            "failures": len(self.failures),
        }


class Orchestrator:
    def __init__(self) -> None:
        self._history: list[AgentResult] = []

    # -- routing ---------------------------------------------------------
    def route(self, tool: str) -> str:
        """The specialist that owns `tool`, or "" if none does."""
        agent = specialist_for(tool)
        return agent.name if agent is not None else ""

    def roster(self) -> dict[str, Any]:
        return {
            name: {
                "description": agent.description,
                "tools": len(agent.tools),
                "timeout_seconds": agent.timeout_seconds,
                "max_retries": agent.max_retries,
                "max_assignments": agent.max_assignments,
            }
            for name, agent in load().items()
        }

    # -- dispatch --------------------------------------------------------
    async def dispatch(self, assignment: Assignment) -> AgentResult:
        """Hand one assignment to its specialist."""
        agent = specialist_for(assignment.tool)
        if agent is None:
            result = AgentResult(
                agent="orchestrator",
                status=AgentStatus.REFUSED,
                error=(
                    f"no specialist owns '{assignment.tool}'; "
                    "it is not a registered tool in any domain"
                ),
            )
            self._history.append(result)
            return result

        audit.record(
            AuditEvent.TOOL_SELECTED,
            task_id=assignment.task_id,
            message=f"{agent.name} agent handling {assignment.tool}",
            detail={"agent": agent.name, "tool": assignment.tool},
        )

        result = await agent.handle(assignment)

        if not result.success:
            fallback = await self._fallback_for(assignment, result)
            if fallback:
                result.data = dict(result.data)
                result.data["fallback"] = fallback
                result.handovers.append(fallback["approach"])

        self._history.append(result)
        return result

    async def _fallback_for(
        self, assignment: Assignment, result: AgentResult
    ) -> dict[str, Any] | None:
        """What to try next, expressed as a strategy rather than a new step.

        Returned as advice for the recovery engine and the user. Nothing here
        executes it — see the module docstring on why the orchestrator does not
        write its own plans.
        """
        # A refusal is a decision, not a fault. Routing around a policy block or
        # a denied permission is exactly what must never happen.
        if result.status is AgentStatus.REFUSED:
            return None

        from agent import strategy
        from agent.world_state import world

        state = await world.snapshot()
        decision = strategy.for_step(assignment.tool, state)
        if not decision.available or not decision.degraded:
            return None

        return {
            "approach": decision.approach.value,
            "reason": decision.reason,
            "rejected": [{"approach": a, "reason": r} for a, r in decision.rejected],
            "advisory_only": True,
        }

    # -- batches ---------------------------------------------------------
    async def run_sequence(self, assignments: list[Assignment]) -> DispatchReport:
        """Run assignments in order, stopping at the first hard failure."""
        report = DispatchReport()
        for assignment in assignments:
            result = await self.dispatch(assignment)
            report.results.append(result)
            if not result.success and not assignment.optional:
                break
        return report

    @staticmethod
    def can_parallelise(assignments: list[Assignment]) -> bool:
        """Whether these may safely run at once.

        Conservative on purpose. Anything that could move the foreground window,
        type, click, or share the single browser session is serialised, which
        leaves observation and system queries as the only genuinely independent
        work on one desktop.
        """
        from agent.world_state import READ_ONLY_TOOLS
        from automation.registry import registry

        if len(assignments) < 2:
            return False

        for assignment in assignments:
            tool = assignment.tool
            if tool not in READ_ONLY_TOOLS:
                return False
            if tool.startswith("browser_"):
                return False  # one session, one page
            if not registry.has(tool):
                return False
            if registry.get(tool).requires_focus:
                return False
        return True

    async def run_parallel(self, assignments: list[Assignment]) -> DispatchReport:
        """Run independent assignments concurrently, or fall back to sequence.

        Falling back rather than refusing matters: the caller asked for the work
        to be done, not for it to be done concurrently.
        """
        if not self.can_parallelise(assignments):
            log.debug("parallel request serialised: assignments can interfere")
            return await self.run_sequence(assignments)

        results = await asyncio.gather(
            *(self.dispatch(a) for a in assignments), return_exceptions=True
        )
        report = DispatchReport()
        for assignment, outcome in zip(assignments, results):
            if isinstance(outcome, BaseException):
                report.results.append(
                    AgentResult(
                        agent=self.route(assignment.tool) or "orchestrator",
                        status=AgentStatus.FAILED,
                        error=f"{type(outcome).__name__}: {outcome}"[:200],
                    )
                )
            else:
                report.results.append(outcome)
        return report

    # -- bookkeeping -----------------------------------------------------
    def reset(self, task_id: str = "") -> None:
        for agent in load().values():
            agent.reset(task_id)
        self._history.clear()

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._history[-limit:]]


orchestrator = Orchestrator()
