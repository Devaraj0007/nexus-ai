"""Post-task self-critique.

After a task finishes, Nexus looks at what it actually did and says what was
wasteful, slow, or wrong. The output is a *report* — it is written to the task
record and shown to the user, and nothing consumes it as an instruction.

That boundary is the point of this module, so it is stated plainly: the agent
may observe its own behaviour, and may not change itself in response. No path
from here edits source, prompts, tool definitions, policies, permissions or
trusted memory. Phase 5's write policy would refuse a model-authored trusted
write anyway; this module simply never attempts one.

What it can legitimately feed is planning *context* — a past task's tool
sequence, surfaced as a hint by `memory.retrieval`, which the planner is free
to ignore and which carries no authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: A step slower than this is worth mentioning. Desktop automation is not fast;
#: this is the threshold where a human notices waiting.
SLOW_STEP_MS = 8_000


@dataclass
class Finding:
    code: str
    message: str
    step_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "step_index": self.step_index}


@dataclass
class TaskEvaluation:
    succeeded: bool = False
    steps_run: int = 0
    steps_failed: int = 0
    steps_skipped: int = 0
    recovery_attempts: int = 0
    duration_ms: int = 0
    findings: list[Finding] = field(default_factory=list)

    @property
    def efficiency(self) -> float:
        """Useful steps as a fraction of steps run. 1.0 means nothing wasted."""
        if not self.steps_run:
            return 0.0
        wasted = self.steps_failed + self.steps_skipped
        return round(max(0.0, (self.steps_run - wasted) / self.steps_run), 3)

    def summary(self) -> str:
        if not self.findings:
            return "clean run"
        return "; ".join(f.message for f in self.findings[:3])

    def to_dict(self) -> dict[str, Any]:
        return {
            "succeeded": self.succeeded,
            "steps_run": self.steps_run,
            "steps_failed": self.steps_failed,
            "steps_skipped": self.steps_skipped,
            "recovery_attempts": self.recovery_attempts,
            "duration_ms": self.duration_ms,
            "efficiency": self.efficiency,
            "summary": self.summary(),
            "findings": [f.to_dict() for f in self.findings],
            #: Stated in the payload so a consumer cannot mistake this for advice
            #: the agent is allowed to act on unilaterally.
            "advisory_only": True,
        }


def evaluate(
    *,
    status: str,
    steps: list[dict[str, Any]],
    recovery_attempts: int = 0,
) -> TaskEvaluation:
    """Critique a finished task from its own step records."""
    evaluation = TaskEvaluation(
        succeeded=status == "completed",
        steps_run=len(steps),
        recovery_attempts=recovery_attempts,
    )

    seen: dict[tuple[str, str], int] = {}

    for step in steps:
        index = int(step.get("index", 0))
        tool = str(step.get("tool", ""))
        duration = int(step.get("duration_ms", 0) or 0)
        evaluation.duration_ms += duration

        if step.get("skipped"):
            evaluation.steps_skipped += 1
            evaluation.findings.append(
                Finding("skipped", f"'{tool}' was skipped: {step.get('message', 'no reason given')}", index)
            )
        elif not step.get("success"):
            evaluation.steps_failed += 1
            evaluation.findings.append(
                Finding("failed", f"'{tool}' failed: {step.get('error') or 'no error recorded'}", index)
            )

        if duration >= SLOW_STEP_MS:
            evaluation.findings.append(
                Finding("slow", f"'{tool}' took {duration / 1000:.1f}s", index)
            )

        signature = (tool, repr(sorted((step.get("parameters") or {}).items())))
        seen[signature] = seen.get(signature, 0) + 1
        if seen[signature] == 2:
            evaluation.findings.append(
                Finding("repeated", f"'{tool}' ran more than once with the same parameters", index)
            )

        verification = step.get("verification") or {}
        if verification.get("verdict") == "uncertain":
            evaluation.findings.append(
                Finding(
                    "unverified",
                    f"'{tool}' could not be verified: {verification.get('reasoning', '')}"[:200],
                    index,
                )
            )

    if recovery_attempts:
        evaluation.findings.append(
            Finding("recovered", f"recovery ran {recovery_attempts} time(s)")
        )

    return evaluation
