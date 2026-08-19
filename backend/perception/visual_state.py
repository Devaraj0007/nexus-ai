"""Normalised visual state, and what changed between two of them (step 16.5).

    BEFORE -> ACTION -> AFTER

`intelligence.statediff` already captures the two halves of a desktop snapshot
— the structural half (which windows exist, which is foreground) and a coarse
greyscale signature of the pixels — and that capture is reused here rather than
rebuilt. What phase 16 adds is a *normalised* state that also knows what the
screen was showing, and a five-way classification the phase 15 verification
system can act on:

    NO_CHANGE           the screen did not move
    EXPECTED_CHANGE     it moved, in the way the step said it would
    UNEXPECTED_CHANGE   it moved, and not in that way
    SIGNIFICANT_CHANGE  most of the screen changed, unexplained
    UNKNOWN             neither comparison was available

`NO_CHANGE` is the one worth having. An action that ran cleanly and moved
nothing is the classic silent failure: the automation library returned success,
the click landed on nothing, and without this the task marches on believing a
menu is open. `SIGNIFICANT_CHANGE` is its opposite and matters for a different
reason — a full-screen repaint after a small action usually means something
else happened, an installer, a lock screen, a different application taking
over, and continuing to type into it would be worse than stopping.

The classification never invents certainty. When neither the structural nor the
visual comparison could be made, the answer is UNKNOWN, and `kernel.verification`
treats UNKNOWN as "no evidence" rather than as evidence of anything.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from intelligence.statediff import (
    VISUAL_CHANGE_THRESHOLD,
    capture_structural,
    capture_visual,
    visual_difference,
)

log = logging.getLogger("nexus.perception.visual_state")

#: Above this fraction of changed grid cells the screen has not been updated,
#: it has been replaced. Chosen above a maximised window's repaint (~0.4-0.5)
#: and below a full desktop switch.
SIGNIFICANT_CHANGE_THRESHOLD = 0.6

#: Words too generic to corroborate an expectation on their own.
_WEAK = frozenset({"the", "and", "that", "with", "from", "into", "will", "should", "open"})


class ChangeClass(str, Enum):
    NO_CHANGE = "no_change"
    EXPECTED_CHANGE = "expected_change"
    UNEXPECTED_CHANGE = "unexpected_change"
    SIGNIFICANT_CHANGE = "significant_change"
    UNKNOWN = "unknown"


@dataclass
class VisualState:
    """One normalised snapshot of the screen."""

    application: str = ""
    window_title: str = ""
    window_titles: list[str] = field(default_factory=list)
    window_count: int = 0
    #: Coarse greyscale grid signature. None when pixels could not be read.
    signature: list[int] | None = None
    screenshot: str = ""
    error: str = ""

    @property
    def has_structure(self) -> bool:
        return bool(self.application or self.window_titles or self.window_count)

    @property
    def has_pixels(self) -> bool:
        return bool(self.signature)

    def to_dict(self) -> dict[str, Any]:
        return {
            "application": self.application,
            "window_title": self.window_title,
            "window_count": self.window_count,
            "window_titles": self.window_titles[:20],
            "has_signature": self.has_pixels,
            "screenshot": self.screenshot,
            "error": self.error,
            "untrusted": True,
        }

    def raw(self) -> dict[str, Any]:
        """The shape `intelligence.statediff.compare` consumes."""
        return {
            "structural": {
                "active_application": self.application,
                "active_window_title": self.window_title,
                "window_count": self.window_count,
                "window_titles": self.window_titles,
            },
            "visual": {"path": self.screenshot, "signature": self.signature},
        }


@dataclass
class VisualChange:
    """What happened between two states, and how sure we are it happened."""

    verdict: ChangeClass = ChangeClass.UNKNOWN
    changed_fields: list[str] = field(default_factory=list)
    opened: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    #: Fraction of grid cells that moved. None when pixels were unavailable.
    visual_difference: float | None = None
    detail: str = ""
    expectation: str = ""

    @property
    def moved(self) -> bool:
        return self.verdict in {
            ChangeClass.EXPECTED_CHANGE,
            ChangeClass.UNEXPECTED_CHANGE,
            ChangeClass.SIGNIFICANT_CHANGE,
        }

    @property
    def conclusive(self) -> bool:
        return self.verdict is not ChangeClass.UNKNOWN

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "moved": self.moved,
            "changed_fields": self.changed_fields,
            "opened": self.opened[:5],
            "closed": self.closed[:5],
            "visual_difference": self.visual_difference,
            "detail": self.detail,
            "expectation": self.expectation,
        }


async def capture() -> VisualState:
    """Snapshot the screen in the normalised shape.

    Never raises: a partial state still compares usefully, and a failure to
    look is not a failure of whatever action is being verified.
    """
    structural = await capture_structural()
    visual = await capture_visual()
    signature = visual.get("signature")
    return VisualState(
        application=str(structural.get("active_application", "")),
        window_title=str(structural.get("active_window_title", "")),
        window_titles=list(structural.get("window_titles") or []),
        window_count=int(structural.get("window_count", 0) or 0),
        signature=[int(v) for v in signature] if signature else None,
        screenshot=str(visual.get("path", "")),
        error=str(structural.get("error") or visual.get("error") or ""),
    )


def _expectation_met(
    expectation: str,
    changed_fields: list[str],
    opened: list[str],
    closed: list[str],
    after: VisualState,
) -> bool:
    """Whether what moved plausibly corroborates what was expected.

    A word overlap, deliberately: this is corroboration against a short phrase
    the plan wrote, not language understanding. It is why a match produces
    EXPECTED_CHANGE rather than a verification PASS on its own.
    """
    words = {
        w for w in (expectation or "").lower().replace("_", " ").split()
        if len(w) > 3 and w not in _WEAK
    }
    if not words:
        return False
    haystack = " ".join(
        [*changed_fields, *opened, *closed, after.window_title, after.application]
    ).lower()
    return any(word in haystack for word in words)


def classify(
    before: VisualState, after: VisualState, *, expectation: str = ""
) -> VisualChange:
    """Decide which of the five things happened between two states."""
    changed_fields: list[str] = []
    if before.application != after.application:
        changed_fields.append("active_application")
    if before.window_title != after.window_title:
        changed_fields.append("active_window_title")
    if before.window_count != after.window_count:
        changed_fields.append("window_count")

    before_titles = set(before.window_titles)
    after_titles = set(after.window_titles)
    opened = sorted(after_titles - before_titles)
    closed = sorted(before_titles - after_titles)
    if opened:
        changed_fields.append("windows_opened")
    if closed:
        changed_fields.append("windows_closed")

    ratio = visual_difference(
        {"signature": before.signature}, {"signature": after.signature}
    )
    pixels_known = ratio >= 0.0
    pixels_moved = ratio >= VISUAL_CHANGE_THRESHOLD if pixels_known else None
    structure_known = before.has_structure or after.has_structure

    change = VisualChange(
        changed_fields=changed_fields,
        opened=opened,
        closed=closed,
        visual_difference=ratio if pixels_known else None,
        expectation=expectation,
    )

    if not structure_known and not pixels_known:
        change.verdict = ChangeClass.UNKNOWN
        change.detail = "neither the window list nor the screen pixels could be compared"
        return change

    if not changed_fields and pixels_moved is False:
        change.verdict = ChangeClass.NO_CHANGE
        change.detail = "nothing moved: no window change and no visible repaint"
        return change

    if not changed_fields and pixels_moved is None:
        # Structure says nothing happened, pixels could not be read. That is
        # weaker than NO_CHANGE and must not be reported as it.
        change.verdict = ChangeClass.UNKNOWN
        change.detail = (
            "no window changed, and the screen could not be compared to confirm it"
        )
        return change

    details: list[str] = []
    if opened:
        details.append("opened: " + ", ".join(opened[:3]))
    if closed:
        details.append("closed: " + ", ".join(closed[:3]))
    if changed_fields and not details:
        details.append("changed: " + ", ".join(changed_fields))
    if pixels_known and ratio > 0:
        details.append(f"{ratio:.0%} of the screen repainted")
    change.detail = "; ".join(details)

    if _expectation_met(expectation, changed_fields, opened, closed, after):
        change.verdict = ChangeClass.EXPECTED_CHANGE
        return change

    if pixels_known and ratio >= SIGNIFICANT_CHANGE_THRESHOLD:
        change.verdict = ChangeClass.SIGNIFICANT_CHANGE
        change.detail = (
            f"{ratio:.0%} of the screen changed, which the step did not predict"
            + (f" ({change.detail})" if details else "")
        )
        return change

    change.verdict = ChangeClass.UNEXPECTED_CHANGE
    return change


async def around(action: Any, *, expectation: str = "") -> tuple[Any, VisualChange]:
    """Run an awaitable between two captures and classify what it did.

    Convenience for callers outside the kernel — the kernel captures its own
    states inline so the before-state is taken at the same instant it gates.
    """
    before = await capture()
    try:
        result = await action
    finally:
        after = await capture()
    return result, classify(before, after, expectation=expectation)
