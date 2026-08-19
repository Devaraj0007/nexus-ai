"""Which mechanism to use for a job, given what the machine can actually do.

Three ways to press a button on a web page, in descending order of reliability:

1. **DOM** (Playwright) — the page tells us what the button is. Exact.
2. **Accessibility tree** (UI Automation) — the application tells us. Exact,
   but coverage varies by framework.
3. **Pixels** (vision/OCR + coordinates) — we are guessing from what it looks
   like. Always last.

The ordering is fixed because reliability is not situational. What *is*
situational is availability: Playwright may not be installed, UIA exposes
nothing for a custom-drawn app, OCR needs Tesseract. This module walks the
ladder and reports the first rung that exists, plus why the ones above it were
skipped — a fallback that happens silently is indistinguishable from a bug.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from agent.world_state import DesktopState


class Approach(str, Enum):
    DOM = "dom"
    ACCESSIBILITY = "accessibility"
    PIXELS = "pixels"
    NONE = "none"


@dataclass
class StrategyDecision:
    approach: Approach
    reason: str = ""
    #: Approaches ruled out, and why. Ordered most-preferred first.
    rejected: list[tuple[str, str]] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return self.approach is not Approach.NONE

    @property
    def degraded(self) -> bool:
        """True when we are not using the most reliable mechanism."""
        return bool(self.rejected) and self.available

    def to_dict(self) -> dict:
        return {
            "approach": self.approach.value,
            "reason": self.reason,
            "degraded": self.degraded,
            "rejected": [{"approach": a, "reason": r} for a, r in self.rejected],
        }


def _playwright_installed() -> bool:
    from automation.browser import _PLAYWRIGHT_OK  # noqa: PLC0415

    return bool(_PLAYWRIGHT_OK)


def for_web(state: DesktopState) -> StrategyDecision:
    """How to drive a web page."""
    rejected: list[tuple[str, str]] = []

    if _playwright_installed():
        return StrategyDecision(Approach.DOM, "Playwright is available", rejected)
    rejected.append((Approach.DOM.value, "Playwright is not installed"))

    if state.capabilities.get("ui_automation"):
        return StrategyDecision(
            Approach.ACCESSIBILITY,
            "no Playwright; driving the browser window through UI Automation",
            rejected,
        )
    rejected.append((Approach.ACCESSIBILITY.value, "UI Automation is unavailable"))

    if state.capabilities.get("screenshot"):
        return StrategyDecision(
            Approach.PIXELS, "no DOM and no accessibility tree; falling back to pixels", rejected
        )
    rejected.append((Approach.PIXELS.value, "screen capture is unavailable"))

    return StrategyDecision(Approach.NONE, "no mechanism available to drive a browser", rejected)


def for_ui_target(state: DesktopState) -> StrategyDecision:
    """How to find and hit a control in a desktop application."""
    rejected: list[tuple[str, str]] = []

    if state.capabilities.get("ui_automation"):
        return StrategyDecision(
            Approach.ACCESSIBILITY, "the application exposes an accessibility tree", rejected
        )
    rejected.append((Approach.ACCESSIBILITY.value, "UI Automation is unavailable"))

    if state.capabilities.get("ocr") and state.capabilities.get("screenshot"):
        return StrategyDecision(
            Approach.PIXELS, "no accessibility tree; reading the screen with OCR", rejected
        )
    if not state.capabilities.get("ocr"):
        rejected.append((Approach.PIXELS.value, "no OCR engine is installed"))
    else:
        rejected.append((Approach.PIXELS.value, "screen capture is unavailable"))

    return StrategyDecision(Approach.NONE, "no way to locate a control on screen", rejected)


def for_step(tool: str, state: DesktopState) -> StrategyDecision:
    """The strategy implied by a planned step, for reporting and recovery."""
    if tool.startswith("browser_"):
        return for_web(state)
    if tool in {"mouse_click", "find_ui_element", "find_button", "find_text", "find_input"}:
        return for_ui_target(state)
    return StrategyDecision(Approach.NONE, "this tool does not choose a strategy")
