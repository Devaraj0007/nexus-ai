"""What the computer currently looks like, cached.

Phase 1–6 asked the machine a fresh question every time a step needed to know
something: is Chrome running, what is focused, is the browser up. Each answer
costs a process enumeration or a UIA round-trip, and a five-step plan asked the
same question five times.

This is the single snapshot the reasoning layer reads instead. It is cached for
a short TTL and invalidated explicitly whenever a tool changes the machine, so
"is Chrome open" is cheap to ask and never answered from a stale world.

Two rules keep it honest:

* **Observation only.** Nothing here acts. It reads the same automation layer
  the tools read; it does not become a second way to reach the OS.
* **Stale is worse than slow.** Any tool that could have changed the desktop
  invalidates the snapshot. A cache that outlives its truth would make the
  agent skip actions that were actually still needed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.config import settings

log = logging.getLogger("nexus.world")

#: Tools that observe without changing anything. Everything else invalidates.
READ_ONLY_TOOLS = frozenset(
    {
        "take_screenshot",
        "observe_screen",
        "analyse_screen",
        "find_ui_element",
        "find_text",
        "find_button",
        "find_input",
        "read_screen_text",
        "get_system_info",
        "list_processes",
        "is_process_running",
        "get_active_window",
        "list_applications",
        "list_directory",
        "read_file",
        "browser_extract_results",
        "browser_extract_text",
    }
)


@dataclass
class DesktopState:
    """A point-in-time reading of the machine."""

    active_application: str = ""
    active_window_title: str = ""
    open_windows: list[dict[str, Any]] = field(default_factory=list)
    running_processes: list[str] = field(default_factory=list)
    browser: dict[str, Any] = field(default_factory=dict)
    capabilities: dict[str, Any] = field(default_factory=dict)
    captured_at: float = 0.0
    error: str = ""

    @property
    def age_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.captured_at)

    @property
    def browser_ready(self) -> bool:
        """A managed browser session exists. `BrowserSession.status()` reports
        `running`; anything else means no session, not an unknown one."""
        return bool(self.browser.get("running"))

    def is_process_running(self, name: str) -> bool:
        needle = (name or "").strip().lower().removesuffix(".exe")
        if not needle:
            return False
        return any(needle == p or needle in p for p in self.running_processes)

    def window_for(self, text: str) -> dict[str, Any] | None:
        """First open window whose title or process mentions `text`."""
        needle = (text or "").strip().lower()
        if not needle:
            return None
        for window in self.open_windows:
            title = str(window.get("title", "")).lower()
            process = str(window.get("process_name", "")).lower()
            if needle in title or needle in process.removesuffix(".exe"):
                return window
        return None

    def is_focused(self, text: str) -> bool:
        needle = (text or "").strip().lower()
        if not needle:
            return False
        return (
            needle in self.active_application.lower().removesuffix(".exe")
            or needle in self.active_window_title.lower()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_application": self.active_application,
            "active_window_title": self.active_window_title,
            "open_windows": self.open_windows[:25],
            "window_count": len(self.open_windows),
            "running_processes": self.running_processes[:40],
            "process_count": len(self.running_processes),
            "browser": self.browser,
            "capabilities": self.capabilities,
            "age_seconds": round(self.age_seconds, 2),
            "error": self.error,
        }


class WorldModel:
    """Owns the cached `DesktopState` and when it may be reused."""

    def __init__(self) -> None:
        self._state: DesktopState | None = None
        self._lock = asyncio.Lock()
        self._invalidated_by: str = ""

    @property
    def ttl(self) -> float:
        return settings.world_state_ttl

    def invalidate(self, reason: str = "") -> None:
        """Mark the snapshot stale. Cheap and safe to call from anywhere."""
        if self._state is not None:
            log.debug("world state invalidated by %s", reason or "unknown")
        self._state = None
        self._invalidated_by = reason

    def invalidate_for_tool(self, tool: str) -> None:
        """Invalidate unless this tool is known to only observe."""
        if tool not in READ_ONLY_TOOLS:
            self.invalidate(tool)

    def cached(self) -> DesktopState | None:
        """The current snapshot if it is still fresh, else None."""
        state = self._state
        if state is None or state.age_seconds > self.ttl:
            return None
        return state

    async def snapshot(self, *, force: bool = False) -> DesktopState:
        """The current desktop state, from cache when it is still fresh."""
        if not force:
            fresh = self.cached()
            if fresh is not None:
                return fresh

        async with self._lock:
            # Another caller may have refreshed while we waited for the lock.
            if not force:
                fresh = self.cached()
                if fresh is not None:
                    return fresh
            state = await self._collect()
            self._state = state
            return state

    async def _collect(self) -> DesktopState:
        """Read the machine. Every source is best-effort: a desktop we can only
        partially see is still worth reasoning about, and a snapshot that raises
        would take the whole task down with it."""
        from automation.browser import session as browser_session
        from automation.processes import top_processes
        from automation.screen import observer

        state = DesktopState(captured_at=time.monotonic())
        problems: list[str] = []

        try:
            window = await observer.active_window()
            state.active_application = window.process_name or ""
            state.active_window_title = window.title or ""
        except Exception as exc:  # noqa: BLE001
            problems.append(f"active window: {exc}")

        try:
            state.open_windows = [w.to_dict() for w in await observer.list_windows()]
        except Exception as exc:  # noqa: BLE001
            problems.append(f"windows: {exc}")

        try:
            processes = await asyncio.to_thread(top_processes, 60, "memory")
            state.running_processes = sorted(
                {str(p.get("name", "")).lower().removesuffix(".exe") for p in processes if p.get("name")}
            )
        except Exception as exc:  # noqa: BLE001
            problems.append(f"processes: {exc}")

        try:
            state.browser = await browser_session.status()
        except Exception as exc:  # noqa: BLE001
            problems.append(f"browser: {exc}")

        try:
            state.capabilities = dict(observer.capabilities)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"capabilities: {exc}")

        state.error = "; ".join(problems)[:300]
        return state


world = WorldModel()
