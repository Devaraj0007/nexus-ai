"""Preconditions: what must already be true before a step is worth running.

The other half of the phase-7 precondition/postcondition pair is **not** here.
Postconditions already exist and have since phase 2: `automation.verifier`
observes the machine after every step and decides whether the expectation held.
Adding a second postcondition system would give two answers to one question, so
this module deliberately covers only the pre-side and defers to the verifier
for the post-side (see `postcondition_owner`).

A precondition returns one of three answers:

``SATISFIED``
    Run the step.
``SKIP``
    The step's goal is *already* true — Chrome is open and focused, so opening
    it again would steal focus and waste a step. Not a failure; the plan moves
    on.
``BLOCKED``
    A dependency is missing. The step would fail; say why now rather than
    letting it fail obscurely.

Skipping is the interesting one. It is what stops "open chrome" from
relaunching a browser the user is already looking at, and it is why this module
reads `world_state` rather than asking the OS again per step.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from agent.world_state import DesktopState

log = logging.getLogger("nexus.conditions")


class ConditionVerdict(str, Enum):
    SATISFIED = "satisfied"
    SKIP = "skip"
    BLOCKED = "blocked"


@dataclass
class ConditionResult:
    verdict: ConditionVerdict = ConditionVerdict.SATISFIED
    reason: str = ""

    @property
    def should_skip(self) -> bool:
        return self.verdict is ConditionVerdict.SKIP

    @property
    def is_blocked(self) -> bool:
        return self.verdict is ConditionVerdict.BLOCKED

    def to_dict(self) -> dict[str, str]:
        return {"verdict": self.verdict.value, "reason": self.reason}


SATISFIED = ConditionResult()


def _skip(reason: str) -> ConditionResult:
    return ConditionResult(verdict=ConditionVerdict.SKIP, reason=reason)


def _blocked(reason: str) -> ConditionResult:
    return ConditionResult(verdict=ConditionVerdict.BLOCKED, reason=reason)


#: (parameters, desktop state) -> verdict
Precondition = Callable[[dict, DesktopState], ConditionResult]


def _open_application(params: dict, state: DesktopState) -> ConditionResult:
    """Opening an application that is already open and focused is a no-op.

    Focus matters: an application running in the background still needs to be
    brought forward, so only the focused case is skipped. The unfocused case
    runs the step, and `open_application` itself focuses rather than relaunches.
    """
    name = str(params.get("name", "")).strip()
    if not name:
        return SATISFIED
    if state.is_focused(name):
        return _skip(f"{name} is already open and in the foreground")
    return SATISFIED


def _close_application(params: dict, state: DesktopState) -> ConditionResult:
    name = str(params.get("name", "")).strip()
    if not name:
        return SATISFIED
    if state.running_processes and not state.is_process_running(name) and not state.window_for(name):
        return _skip(f"{name} is not running")
    return SATISFIED


def _focus_application(params: dict, state: DesktopState) -> ConditionResult:
    name = str(params.get("name", "")).strip()
    if not name:
        return SATISFIED
    if state.is_focused(name):
        return _skip(f"{name} is already in the foreground")
    if state.open_windows and state.window_for(name) is None:
        return _blocked(f"{name} has no open window to focus")
    return SATISFIED


def _needs_browser(params: dict, state: DesktopState) -> ConditionResult:
    """Browser steps need a session. `browser_open` is what creates one."""
    if state.browser and not state.browser_ready:
        return _blocked("no browser session is open; run browser_open first")
    return SATISFIED


def _browser_open(params: dict, state: DesktopState) -> ConditionResult:
    if state.browser_ready:
        return _skip("a browser session is already open")
    return SATISFIED


#: Only tools where a precondition genuinely changes the outcome. A tool absent
#: from this table always runs — silence here means "no opinion", never "unsafe".
PRECONDITIONS: dict[str, Precondition] = {
    "open_application": _open_application,
    "close_application": _close_application,
    "focus_application": _focus_application,
    "browser_open": _browser_open,
    "browser_navigate": _needs_browser,
    "browser_search": _needs_browser,
    "browser_click": _needs_browser,
    "browser_type": _needs_browser,
    "browser_scroll": _needs_browser,
    "browser_extract_results": _needs_browser,
    "browser_extract_text": _needs_browser,
    "browser_new_tab": _needs_browser,
    "browser_switch_tab": _needs_browser,
    "browser_close_tab": _needs_browser,
}


def check(tool: str, parameters: dict, state: DesktopState) -> ConditionResult:
    """Evaluate the precondition for `tool`, if it has one."""
    condition = PRECONDITIONS.get(tool)
    if condition is None:
        return SATISFIED
    try:
        return condition(parameters or {}, state)
    except Exception as exc:  # noqa: BLE001 - a broken condition must not block work
        log.debug("precondition for %s raised: %s", tool, exc)
        return SATISFIED


def has_precondition(tool: str) -> bool:
    return tool in PRECONDITIONS


def postcondition_owner(tool: str) -> str:
    """Where this tool's postcondition is actually enforced.

    Exists so the answer is discoverable in code rather than in a comment: the
    verifier owns every postcondition, and this module owns none.
    """
    return "automation.verifier"
