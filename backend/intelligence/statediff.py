"""Before/after state comparison (phase 11, step 13).

The verifier already answers "did the expectation hold". This answers a
different and blunter question: **did anything change at all**, and was it what
we expected. That matters for actions whose success has no crisp postcondition
— a click that should open a menu, a keystroke that should update a field.

Four verdicts, and UNCHANGED is the interesting one: an action that ran cleanly
and moved nothing is the classic silent failure. The automation library
returned success, the click landed on nothing, and without this comparison the
task would march on believing a menu was open.

Visual comparison is coarse on purpose. A downscaled greyscale signature over
a grid of cells is enough to answer "did the screen move", costs a few
milliseconds, and does not pretend to be image understanding. Where a
structural answer exists — window titles, focus, the process list — that is
preferred, because it says *what* changed rather than *that* it did.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

log = logging.getLogger("nexus.intelligence.statediff")

#: Fraction of grid cells that must differ before the screen counts as changed.
#: Below this is cursor blink and clock ticks.
VISUAL_CHANGE_THRESHOLD = 0.02

#: Grid the screenshot is reduced to. Small enough to be cheap, large enough
#: that a dialog appearing in one corner still registers.
GRID = 16


class ChangeVerdict(str, Enum):
    UNCHANGED = "unchanged"
    EXPECTED_CHANGE = "expected_change"
    UNEXPECTED_CHANGE = "unexpected_change"
    UNKNOWN = "unknown"


@dataclass
class StateDiff:
    verdict: ChangeVerdict = ChangeVerdict.UNKNOWN
    changed_fields: list[str] = field(default_factory=list)
    visual_difference: float | None = None
    detail: str = ""
    before: dict[str, Any] = field(default_factory=dict)
    after: dict[str, Any] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return self.verdict in {ChangeVerdict.EXPECTED_CHANGE, ChangeVerdict.UNEXPECTED_CHANGE}

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "changed": self.changed,
            "changed_fields": self.changed_fields,
            "visual_difference": self.visual_difference,
            "detail": self.detail,
        }


async def capture_structural() -> dict[str, Any]:
    """The cheap, meaningful half of the state: what is focused and open."""
    state: dict[str, Any] = {}
    try:
        from automation.screen import observer

        window = await observer.active_window()
        state["active_application"] = window.process_name or ""
        state["active_window_title"] = window.title or ""
        windows = await observer.list_windows()
        state["window_count"] = len(windows)
        state["window_titles"] = sorted(
            str(w.to_dict().get("title", ""))[:80] for w in windows
        )[:30]
    except Exception as exc:  # noqa: BLE001 - a partial snapshot still compares
        state["error"] = str(exc)[:160]
    return state


async def capture_visual() -> dict[str, Any]:
    """A coarse greyscale signature of the screen."""
    try:
        from automation.screen import observer

        shot = await observer.capture()
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:160]}

    try:
        from vision import processor

        image = processor.load(shot.path)
        if image is None:
            return {"path": shot.path, "signature": None}

        import cv2  # type: ignore

        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(grey, (GRID, GRID), interpolation=cv2.INTER_AREA)
        return {"path": shot.path, "signature": [int(v) for v in small.flatten()]}
    except Exception as exc:  # noqa: BLE001 - no OpenCV is a degraded, not failed, state
        log.debug("visual signature unavailable: %s", exc)
        return {"path": shot.path, "signature": None}


def visual_difference(before: dict[str, Any], after: dict[str, Any]) -> float:
    """Fraction of grid cells that changed materially. -1.0 when unknowable."""
    first = before.get("signature")
    second = after.get("signature")
    if not first or not second or len(first) != len(second):
        return -1.0
    # 12 levels of 255 is past JPEG noise and below a real repaint.
    changed = sum(1 for a, b in zip(first, second) if abs(int(a) - int(b)) > 12)
    return round(changed / len(first), 4)


async def capture() -> dict[str, Any]:
    """A full before/after snapshot: structural plus visual."""
    structural = await capture_structural()
    visual = await capture_visual()
    return {"structural": structural, "visual": visual}


def compare(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    expectation: str = "",
) -> StateDiff:
    """Decide what happened between two snapshots.

    `expectation` is the plan's own words for what should have changed. It is
    matched loosely against the fields that actually moved — this is a
    corroboration, not a language model, and it says UNKNOWN rather than
    guessing when it cannot tell.
    """
    before_structural = before.get("structural") or {}
    after_structural = after.get("structural") or {}

    changed_fields: list[str] = []
    for key in ("active_application", "active_window_title", "window_count"):
        if before_structural.get(key) != after_structural.get(key):
            changed_fields.append(key)

    before_titles = set(before_structural.get("window_titles") or [])
    after_titles = set(after_structural.get("window_titles") or [])
    opened = sorted(after_titles - before_titles)
    closed = sorted(before_titles - after_titles)
    if opened:
        changed_fields.append("windows_opened")
    if closed:
        changed_fields.append("windows_closed")

    ratio = visual_difference(before.get("visual") or {}, after.get("visual") or {})
    visual_moved = ratio >= VISUAL_CHANGE_THRESHOLD if ratio >= 0 else None

    if not changed_fields and visual_moved is None:
        return StateDiff(
            verdict=ChangeVerdict.UNKNOWN,
            visual_difference=None,
            detail="neither structural nor visual comparison was available",
            before=before_structural,
            after=after_structural,
        )

    if not changed_fields and visual_moved is False:
        return StateDiff(
            verdict=ChangeVerdict.UNCHANGED,
            visual_difference=ratio,
            detail="nothing moved: no window change and no visible repaint",
            before=before_structural,
            after=after_structural,
        )

    detail_parts: list[str] = []
    if opened:
        detail_parts.append(f"opened: {', '.join(opened[:3])}")
    if closed:
        detail_parts.append(f"closed: {', '.join(closed[:3])}")
    if changed_fields and not detail_parts:
        detail_parts.append("changed: " + ", ".join(changed_fields))
    if visual_moved:
        detail_parts.append(f"{ratio:.0%} of the screen repainted")

    verdict = ChangeVerdict.UNEXPECTED_CHANGE
    if expectation:
        haystack = " ".join(
            [*changed_fields, *opened, *closed, str(after_structural.get("active_window_title", ""))]
        ).lower()
        words = {w for w in expectation.lower().split() if len(w) > 3}
        if words and any(w in haystack for w in words):
            verdict = ChangeVerdict.EXPECTED_CHANGE
    else:
        # With nothing to compare against, "something changed" is all we can
        # honestly claim — and that is not evidence of the *right* change.
        verdict = ChangeVerdict.UNEXPECTED_CHANGE

    return StateDiff(
        verdict=verdict,
        changed_fields=changed_fields,
        visual_difference=ratio if ratio >= 0 else None,
        detail="; ".join(detail_parts),
        before=before_structural,
        after=after_structural,
    )
