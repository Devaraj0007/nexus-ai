"""Judging whether the work actually satisfied the request.

Step-level verification already exists and is not duplicated here:
`automation.verifier` observes the machine after each action and decides whether
that action did what it said. This agent asks the question one level up — the
steps all passed, but did the *task* deliver what was asked for?

Those are genuinely different questions. Every step of "find three Python jobs
and save a report" can succeed while the report contains one job, because no
individual step was responsible for the number three.

The requirements it checks are structural and stated up front, not inferred by
a model after the fact. A verifier that decides for itself what success meant is
a verifier that always passes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from agents.messages import AgentResult, AgentStatus

log = logging.getLogger("nexus.agents.verification")


@dataclass
class Requirement:
    """One checkable claim about the outcome."""

    key: str
    description: str
    satisfied: bool = False
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "description": self.description,
            "satisfied": self.satisfied,
            "detail": self.detail,
        }


@dataclass
class VerificationReport:
    requirements: list[Requirement] = field(default_factory=list)

    @property
    def satisfied(self) -> bool:
        return bool(self.requirements) and all(r.satisfied for r in self.requirements)

    @property
    def unmet(self) -> list[Requirement]:
        return [r for r in self.requirements if not r.satisfied]

    def summary(self) -> str:
        if not self.requirements:
            return "nothing to verify"
        if self.satisfied:
            return f"all {len(self.requirements)} requirement(s) met"
        return "; ".join(f"{r.key}: {r.detail or 'not met'}" for r in self.unmet[:3])

    def to_dict(self) -> dict[str, Any]:
        return {
            "satisfied": self.satisfied,
            "summary": self.summary(),
            "requirements": [r.to_dict() for r in self.requirements],
            "unmet": len(self.unmet),
        }


class VerificationAgent:
    name = "verification"
    description = "Checks the finished task against what was actually asked for"

    def check_count(
        self, items: list[Any], expected: int, *, what: str = "results"
    ) -> Requirement:
        found = len(items)
        return Requirement(
            key=f"{what}_count",
            description=f"at least {expected} {what}",
            satisfied=found >= expected,
            detail=f"found {found}, needed {expected}",
        )

    def check_file(self, path: str) -> Requirement:
        """A file the task claims to have written must exist and be non-empty.

        Checked on disk rather than trusted from the step result: "the write
        tool returned success" and "the file is there" have been different
        things often enough to be worth the stat call.
        """
        from pathlib import Path

        target = Path(path) if path else None
        if target is None or not path:
            return Requirement("file", "a file was written", False, "no path was recorded")

        try:
            exists = target.is_file()
            size = target.stat().st_size if exists else 0
        except OSError as exc:
            return Requirement("file", f"{path} exists", False, f"could not check: {exc}")

        return Requirement(
            key="file",
            description=f"{target.name} exists and has content",
            satisfied=exists and size > 0,
            detail=(f"{size} bytes" if exists else "file not found"),
        )

    def check_steps(self, steps: list[dict[str, Any]]) -> Requirement:
        failed = [s for s in steps if not s.get("success")]
        return Requirement(
            key="steps",
            description="every required step succeeded",
            satisfied=not failed,
            detail=(
                "all steps passed"
                if not failed
                else f"{len(failed)} step(s) failed: "
                + ", ".join(str(s.get("tool")) for s in failed[:3])
            ),
        )

    def verify(self, requirements: list[Requirement]) -> AgentResult:
        report = VerificationReport(requirements=requirements)
        return AgentResult(
            agent=self.name,
            status=AgentStatus.OK if report.satisfied else AgentStatus.FAILED,
            summary=report.summary(),
            error="" if report.satisfied else report.summary(),
            data=report.to_dict(),
        )


verification_agent = VerificationAgent()
