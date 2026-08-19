"""Smart waiting (phase 11, step 14).

`sleep(5)` is wrong twice: it is too long when the window appeared in 200ms,
and too short when the machine is busy. Worse, it teaches the caller nothing —
after five seconds you still do not know whether the thing happened.

`wait_until` polls a condition and returns *what it observed*, so the caller
can distinguish "it appeared after 900ms" from "it never appeared" from "the
check itself kept failing". Every wait is bounded; there is no unbounded path.

The conditions are deliberately built from the existing observation layer —
`automation.screen.observer`, the browser session, the process list — rather
than a new one.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

log = logging.getLogger("nexus.intelligence.waiting")

#: Poll interval. Fast enough to feel instant, slow enough not to spin a core.
DEFAULT_INTERVAL = 0.25
DEFAULT_TIMEOUT = 15.0
#: Nothing may wait longer than this, whatever it asks for.
MAX_TIMEOUT = 120.0


class WaitOutcome(str, Enum):
    SATISFIED = "satisfied"
    TIMEOUT = "timeout"
    ERROR = "error"


@dataclass
class WaitResult:
    outcome: WaitOutcome
    waited_ms: int
    polls: int = 0
    detail: str = ""
    observed: Any = None
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.outcome is WaitOutcome.SATISFIED

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "ok": self.ok,
            "waited_ms": self.waited_ms,
            "polls": self.polls,
            "detail": self.detail,
            "errors": self.errors[:5],
        }


Condition = Callable[[], Awaitable[Any]]


async def wait_until(
    condition: Condition,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    interval: float = DEFAULT_INTERVAL,
    description: str = "condition",
) -> WaitResult:
    """Poll `condition` until it returns something truthy, or time out.

    A condition that raises is recorded and retried — an application mid-launch
    routinely makes a UIA query fail for a moment, and treating that first
    stumble as fatal would make waiting useless precisely when it is needed.
    Persistent failure still surfaces: the errors are on the result.
    """
    budget = max(0.1, min(float(timeout), MAX_TIMEOUT))
    started = time.perf_counter()
    polls = 0
    errors: list[str] = []

    while True:
        polls += 1
        try:
            observed = await condition()
            if observed:
                return WaitResult(
                    outcome=WaitOutcome.SATISFIED,
                    waited_ms=int((time.perf_counter() - started) * 1000),
                    polls=polls,
                    detail=f"{description} became true",
                    observed=observed,
                    errors=errors,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - transient during app startup
            errors.append(f"{type(exc).__name__}: {exc}"[:160])

        elapsed = time.perf_counter() - started
        if elapsed >= budget:
            # Every error being the same one means the check is broken, not slow.
            if errors and len(set(errors)) == 1 and polls == len(errors):
                return WaitResult(
                    outcome=WaitOutcome.ERROR,
                    waited_ms=int(elapsed * 1000),
                    polls=polls,
                    detail=f"{description} could never be checked: {errors[0]}",
                    errors=errors,
                )
            return WaitResult(
                outcome=WaitOutcome.TIMEOUT,
                waited_ms=int(elapsed * 1000),
                polls=polls,
                detail=f"{description} was still not true after {budget:.1f}s",
                errors=errors,
            )

        await asyncio.sleep(min(interval, budget - elapsed))


# ---------------------------------------------------------------------------
# Conditions, built on the existing observation layer.
# ---------------------------------------------------------------------------


def window_exists(text: str) -> Condition:
    """A window whose title or process mentions `text`."""

    async def check() -> Any:
        from automation.screen import observer

        needle = text.strip().lower()
        for window in await observer.list_windows():
            data = window.to_dict()
            if needle in str(data.get("title", "")).lower() or needle in str(
                data.get("process_name", "")
            ).lower().removesuffix(".exe"):
                return data
        return None

    return check


def window_focused(text: str) -> Condition:
    async def check() -> Any:
        from automation.screen import observer

        window = await observer.active_window()
        needle = text.strip().lower()
        haystack = f"{window.title or ''} {window.process_name or ''}".lower()
        return window.to_dict() if needle in haystack else None

    return check


def window_gone(text: str) -> Condition:
    """Inverted: satisfied when nothing matches any more."""
    exists = window_exists(text)

    async def check() -> Any:
        return True if await exists() is None else None

    return check


def process_running(name: str) -> Condition:
    async def check() -> Any:
        from automation.processes import top_processes

        needle = name.strip().lower().removesuffix(".exe")
        processes = await asyncio.to_thread(top_processes, 80, "memory")
        for process in processes:
            if needle in str(process.get("name", "")).lower().removesuffix(".exe"):
                return process
        return None

    return check


def browser_ready() -> Condition:
    async def check() -> Any:
        from automation.browser import session

        status = await session.status()
        return status if status.get("running") else None

    return check


def page_loaded(url_fragment: str = "") -> Condition:
    """The page finished loading, optionally at a particular URL."""

    async def check() -> Any:
        from automation.browser import session

        page = await session.require_page()
        state = await page.evaluate("() => document.readyState")
        if state != "complete":
            return None
        if url_fragment and url_fragment.lower() not in (page.url or "").lower():
            return None
        return {"url": page.url, "ready_state": state}

    return check


def element_visible(query: str) -> Condition:
    """A named control is on screen, via the accessibility tree."""

    async def check() -> Any:
        from vision.element_detector import detector

        element = await detector.find(query, allow_ocr=False)
        return element.to_dict() if element is not None else None

    return check


def element_gone(query: str) -> Condition:
    visible = element_visible(query)

    async def check() -> Any:
        return True if await visible() is None else None

    return check


def screen_changed(threshold: float = 0.02) -> Condition:
    """The screen is meaningfully different from when this was created.

    Captures its baseline once, at construction, so repeated polls compare
    against the moment before the action rather than against each other.
    """
    from intelligence.statediff import capture_visual, visual_difference

    baseline: dict[str, Any] = {}

    async def check() -> Any:
        nonlocal baseline
        if not baseline:
            baseline = await capture_visual()
            return None
        current = await capture_visual()
        ratio = visual_difference(baseline, current)
        return {"difference": ratio} if ratio >= threshold else None

    return check
