"""Explicit goal state.

Before this, "what is Nexus doing" could only be answered by reading a list of
step dicts and inferring. That is fine for a log and useless for a UI, a
recovery decision, or a user asking "how far along are you".

`GoalState` is derived, never authored: it is projected from the plan and the
steps that have finished, so it cannot drift from what actually happened. There
is no setter that says "you are 70% done".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.task_decomposer import Complexity


@dataclass
class SubGoal:
    """One stage of the plan, named for a human."""

    key: str
    description: str
    tool: str = ""
    index: int = 0
    status: str = "pending"  # pending | done | failed | skipped

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "description": self.description,
            "tool": self.tool,
            "index": self.index,
            "status": self.status,
        }


def _key_for(tool: str, index: int) -> str:
    """A stable, readable identifier for a step: `browser_open` -> `browser_opened`."""
    base = (tool or f"step_{index}").strip().lower()
    if base.endswith("e"):
        return f"{base}d"
    if base.endswith("y"):
        return f"{base[:-1]}ied"
    return f"{base}ed"


@dataclass
class GoalState:
    goal: str = ""
    status: str = "pending"
    complexity: str = Complexity.SIMPLE.value
    subgoals: list[SubGoal] = field(default_factory=list)

    @property
    def completed(self) -> list[str]:
        return [s.key for s in self.subgoals if s.status in {"done", "skipped"}]

    @property
    def remaining(self) -> list[str]:
        return [s.key for s in self.subgoals if s.status == "pending"]

    @property
    def failed(self) -> list[str]:
        return [s.key for s in self.subgoals if s.status == "failed"]

    @property
    def current(self) -> SubGoal | None:
        for subgoal in self.subgoals:
            if subgoal.status == "pending":
                return subgoal
        return None

    @property
    def next_action(self) -> str:
        subgoal = self.current
        return subgoal.description if subgoal else ""

    @property
    def progress(self) -> float:
        if not self.subgoals:
            return 0.0
        settled = sum(1 for s in self.subgoals if s.status != "pending")
        return round(settled / len(self.subgoals), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "status": self.status,
            "complexity": self.complexity,
            "completed": self.completed,
            "remaining": self.remaining,
            "failed": self.failed,
            "current": self.current.to_dict() if self.current else None,
            "next_action": self.next_action,
            "progress": self.progress,
            "subgoals": [s.to_dict() for s in self.subgoals],
        }


def build(
    *,
    goal: str,
    plan: list[dict[str, Any]],
    completed_steps: list[dict[str, Any]] | None = None,
    failed_steps: list[dict[str, Any]] | None = None,
    status: str = "pending",
    complexity: str = Complexity.SIMPLE.value,
) -> GoalState:
    """Project the current goal state from the plan and what has happened.

    Steps are matched by index, which is what the executor records, so a plan
    revised mid-flight by the recovery engine re-projects cleanly rather than
    inheriting stale statuses.
    """
    state = GoalState(goal=goal, status=status, complexity=complexity)

    by_index: dict[int, str] = {}
    for step in completed_steps or []:
        by_index[int(step.get("index", -1))] = "skipped" if step.get("skipped") else "done"
    for step in failed_steps or []:
        by_index[int(step.get("index", -1))] = "failed"

    for index, raw in enumerate(plan or []):
        tool = str(raw.get("tool", ""))
        state.subgoals.append(
            SubGoal(
                key=_key_for(tool, index),
                description=str(raw.get("description") or tool or f"step {index + 1}"),
                tool=tool,
                index=index,
                status=by_index.get(index, "pending"),
            )
        )

    return state
