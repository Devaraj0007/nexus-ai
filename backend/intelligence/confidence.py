"""One vocabulary for how sure Nexus is (phase 11, step 9).

Confidence was previously a bare float scattered across the codebase — the
intent classifier, the element detector and the verifier each had one, on
different scales, with different meanings, and a missing value defaulted to
0.5. That default is the problem this module exists to remove: 0.5 reads as
"moderately sure" when what actually happened was "nobody measured".

So confidence here is either a real measurement or `UNKNOWN`, and the two are
different types of thing rather than different numbers. Combining them keeps
the distinction: an aggregate containing an unknown stage is itself qualified,
never quietly averaged into false precision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable


class Stage(str, Enum):
    """Where in the pipeline a confidence was measured."""

    PERCEPTION = "perception"
    INTENT = "intent"
    TARGET = "target"
    PLANNING = "planning"
    ACTION = "action"
    VERIFICATION = "verification"


class Band(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


#: Act freely at or above this; below it, ask rather than guess.
ACT_THRESHOLD = 0.75
#: Below this a match is too weak to act on at all.
FLOOR = 0.45


@dataclass(frozen=True)
class Confidence:
    """A measurement, or an explicit absence of one."""

    value: float | None
    source: str = ""
    stage: Stage | None = None

    @property
    def known(self) -> bool:
        return self.value is not None

    @property
    def band(self) -> Band:
        if self.value is None:
            return Band.UNKNOWN
        if self.value >= ACT_THRESHOLD:
            return Band.HIGH
        if self.value >= FLOOR:
            return Band.MEDIUM
        return Band.LOW

    @property
    def actionable(self) -> bool:
        """Whether this alone justifies acting without asking.

        UNKNOWN is not actionable. That is the whole point: an unmeasured stage
        must not inherit the benefit of the doubt.
        """
        return self.value is not None and self.value >= ACT_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "band": self.band.value,
            "known": self.known,
            "source": self.source,
            "stage": self.stage.value if self.stage else None,
        }

    def __str__(self) -> str:
        return "unknown" if self.value is None else f"{self.value:.2f}"

    @classmethod
    def measured(cls, value: float, *, source: str, stage: Stage | None = None) -> "Confidence":
        return cls(value=max(0.0, min(1.0, float(value))), source=source, stage=stage)

    @classmethod
    def unknown(cls, *, source: str = "", stage: Stage | None = None) -> "Confidence":
        return cls(value=None, source=source or "not measured", stage=stage)


#: The canonical absence. Importable so callers do not invent their own.
UNKNOWN = Confidence.unknown()


@dataclass
class ConfidenceReport:
    """Per-stage confidence for one task, and what it means as a whole."""

    stages: dict[Stage, Confidence] = field(default_factory=dict)

    def record(self, stage: Stage, confidence: Confidence) -> None:
        self.stages[stage] = confidence

    def measure(self, stage: Stage, value: float | None, *, source: str) -> None:
        """Record a value that may or may not exist, without guessing."""
        self.stages[stage] = (
            Confidence.measured(value, source=source, stage=stage)
            if value is not None
            else Confidence.unknown(source=source, stage=stage)
        )

    def get(self, stage: Stage) -> Confidence:
        return self.stages.get(stage, UNKNOWN)

    @property
    def known_stages(self) -> list[Confidence]:
        return [c for c in self.stages.values() if c.known]

    @property
    def unknown_stages(self) -> list[Stage]:
        return [s for s, c in self.stages.items() if not c.known]

    @property
    def weakest(self) -> Confidence:
        """The limiting stage. A chain is as sure as its least sure link, and
        averaging would let a confident classifier paper over a guessed target."""
        known = self.known_stages
        if not known:
            return UNKNOWN
        return min(known, key=lambda c: c.value or 0.0)

    @property
    def overall(self) -> Confidence:
        return self.weakest

    @property
    def complete(self) -> bool:
        """True when every stage recorded so far was actually measured."""
        return bool(self.stages) and not self.unknown_stages

    def should_ask(self) -> tuple[bool, str]:
        """Whether to stop and ask the user, and why."""
        if not self.stages:
            return True, "nothing has been measured yet"
        unknown = self.unknown_stages
        if unknown:
            return True, f"unmeasured: {', '.join(s.value for s in unknown)}"
        weakest = self.weakest
        if not weakest.actionable:
            return True, (
                f"{weakest.stage.value if weakest.stage else 'a stage'} confidence is "
                f"{weakest} ({weakest.band.value})"
            )
        return False, ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stages": {s.value: c.to_dict() for s, c in self.stages.items()},
            "overall": self.overall.to_dict(),
            "complete": self.complete,
            "unknown": [s.value for s in self.unknown_stages],
        }


def combine(values: Iterable[Confidence]) -> Confidence:
    """Combine independent confidences into one, conservatively.

    Returns UNKNOWN if any input is unknown rather than averaging over the gap:
    a pipeline with an unmeasured stage is not partially sure, it is unsure.
    """
    items = list(values)
    if not items or any(not c.known for c in items):
        return UNKNOWN
    return Confidence.measured(
        min(c.value or 0.0 for c in items), source="combined", stage=None
    )
