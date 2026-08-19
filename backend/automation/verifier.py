"""Result verification and desktop-hijack protection.

Two responsibilities:

* **Deterministic verification** — for most tools we can *check* rather than
  guess: did the process appear, does the folder exist, did the URL change.
  Hard evidence beats asking a model, so the AI verifier is only consulted when
  nothing here is conclusive.
* **Hijack protection** — a snapshot of the foreground window is taken before a
  focus-sensitive action and compared afterwards. An unexpected switch halts the
  task rather than typing into whatever appeared (spec section 28).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai.schemas import Verification, VerificationVerdict
from automation.registry import ToolSpec
from automation.screen import Observation, WindowInfo, observer
from security.audit import AuditEvent, audit

log = logging.getLogger("nexus.verifier")


@dataclass
class FocusGuard:
    """Snapshot of the foreground window taken before an action."""

    title: str
    process_name: str
    handle: int

    @classmethod
    def from_window(cls, window: WindowInfo) -> "FocusGuard":
        return cls(title=window.title, process_name=window.process_name, handle=window.handle)

    def compare(self, current: WindowInfo) -> tuple[bool, str]:
        """Returns (stable, explanation)."""
        if self.handle and current.handle and self.handle == current.handle:
            return True, ""
        if self.process_name and self.process_name == current.process_name:
            return True, "same application, different window"
        return False, (
            f"foreground changed from '{self.title or self.process_name or 'unknown'}' "
            f"to '{current.title or current.process_name or 'unknown'}'"
        )


class Verifier:
    """Deterministic post-conditions per tool."""

    async def snapshot_focus(self) -> FocusGuard:
        return FocusGuard.from_window(await observer.active_window())

    async def check_hijack(
        self, guard: FocusGuard, *, task_id: str | None = None
    ) -> tuple[bool, str]:
        """True when the desktop is still where we left it."""
        current = await observer.active_window()
        stable, why = guard.compare(current)
        if not stable:
            audit.record(
                AuditEvent.HIJACK_DETECTED,
                task_id=task_id,
                message=why,
                detail={
                    "expected": {"title": guard.title, "process": guard.process_name},
                    "actual": current.to_dict(),
                },
            )
        return stable, why

    # -- deterministic checks -------------------------------------------
    async def verify(
        self,
        *,
        spec: ToolSpec,
        parameters: dict[str, Any],
        result: dict[str, Any],
        observation: Observation | None = None,
    ) -> Verification:
        """Return a conclusive verdict when we can prove one, else UNCERTAIN."""
        name = spec.name
        data = result.get("data") or {}

        # A tool that reported failure has failed. No further evidence needed.
        if not result.get("success"):
            return Verification(
                verdict=VerificationVerdict.FAIL,
                confidence=0.95,
                evidence=str(result.get("error") or "the tool reported failure"),
                reasoning="the executor itself reported failure",
            )

        handler = getattr(self, f"_verify_{name}", None)
        if handler is not None:
            try:
                verdict = await handler(parameters, data, observation)
                if verdict is not None:
                    return verdict
            except Exception as exc:  # noqa: BLE001 - verification must not crash a task
                log.warning("verifier for %s raised: %s", name, exc)

        # Tools whose own success flag is trustworthy (pure reads).
        if spec.category in {"observation", "system"} or spec.permission_level == 0:
            return Verification(
                verdict=VerificationVerdict.PASS,
                confidence=0.8,
                evidence=str(result.get("message", ""))[:200],
                reasoning="read-only tool completed successfully",
            )

        return Verification(
            verdict=VerificationVerdict.UNCERTAIN,
            confidence=0.4,
            evidence=str(result.get("message", ""))[:200],
            reasoning="no deterministic post-condition available for this tool",
        )

    # -- per-tool post-conditions ----------------------------------------
    async def _verify_open_application(
        self, params: dict[str, Any], data: dict[str, Any], obs: Observation | None
    ) -> Verification | None:
        from automation.applications import is_running, resolve_application

        app = resolve_application(str(params.get("name", "")))
        if app is None:
            return None
        running, evidence = await is_running(app)
        return Verification(
            verdict=VerificationVerdict.PASS if running else VerificationVerdict.FAIL,
            confidence=0.95,
            evidence=f"{app.display} running={running} ({evidence.get('via', 'no evidence')})",
            reasoning="checked the process table and the window list directly",
        )

    async def _verify_close_application(
        self, params: dict[str, Any], data: dict[str, Any], obs: Observation | None
    ) -> Verification | None:
        from automation.applications import is_running, resolve_application

        app = resolve_application(str(params.get("name", "")))
        if app is None:
            return None
        running, _ = await is_running(app)
        return Verification(
            verdict=VerificationVerdict.FAIL if running else VerificationVerdict.PASS,
            confidence=0.95,
            evidence=f"{app.display} still running={running}",
            reasoning="checked the process table and the window list directly",
        )

    async def _verify_create_folder(
        self, params: dict[str, Any], data: dict[str, Any], obs: Observation | None
    ) -> Verification | None:
        path = data.get("path")
        if not path:
            return None
        exists = Path(path).is_dir()
        return Verification(
            verdict=VerificationVerdict.PASS if exists else VerificationVerdict.FAIL,
            confidence=1.0,
            evidence=f"{path} is_dir={exists}",
            reasoning="checked the filesystem directly",
        )

    async def _verify_create_file(
        self, params: dict[str, Any], data: dict[str, Any], obs: Observation | None
    ) -> Verification | None:
        path = data.get("path")
        if not path:
            return None
        exists = Path(path).is_file()
        return Verification(
            verdict=VerificationVerdict.PASS if exists else VerificationVerdict.FAIL,
            confidence=1.0,
            evidence=f"{path} is_file={exists}",
            reasoning="checked the filesystem directly",
        )

    _verify_write_file = _verify_create_file

    async def _verify_delete_file(
        self, params: dict[str, Any], data: dict[str, Any], obs: Observation | None
    ) -> Verification | None:
        path = params.get("path")
        if not path:
            return None
        gone = not Path(str(path)).exists()
        return Verification(
            verdict=VerificationVerdict.PASS if gone else VerificationVerdict.FAIL,
            confidence=1.0,
            evidence=f"{path} exists={not gone}",
            reasoning="checked the filesystem directly",
        )

    async def _verify_rename_item(
        self, params: dict[str, Any], data: dict[str, Any], obs: Observation | None
    ) -> Verification | None:
        destination = data.get("to")
        if not destination:
            return None
        exists = Path(destination).exists()
        return Verification(
            verdict=VerificationVerdict.PASS if exists else VerificationVerdict.FAIL,
            confidence=1.0,
            evidence=f"{destination} exists={exists}",
            reasoning="checked the filesystem directly",
        )

    _verify_move_item = _verify_rename_item

    async def _verify_browser_navigate(
        self, params: dict[str, Any], data: dict[str, Any], obs: Observation | None
    ) -> Verification | None:
        from automation.browser import session

        if not session.running:
            return Verification(
                verdict=VerificationVerdict.FAIL,
                confidence=0.9,
                evidence="the browser session is not running",
                reasoning="checked the browser session directly",
            )
        try:
            current = session.page.url
        except RuntimeError:
            return None

        requested = str(params.get("url", ""))
        # Compare hosts: redirects and query rewrites are normal.
        from urllib.parse import urlparse

        want = urlparse(requested).hostname or ""
        got = urlparse(current).hostname or ""
        match = bool(want) and (want in got or got in want)
        status = data.get("status")
        http_ok = status is None or int(status) < 400

        return Verification(
            verdict=VerificationVerdict.PASS if (match and http_ok) else VerificationVerdict.FAIL,
            confidence=0.9,
            evidence=f"landed on {current} (HTTP {status})",
            reasoning="compared the requested host with the loaded page",
        )

    async def _verify_browser_search(
        self, params: dict[str, Any], data: dict[str, Any], obs: Observation | None
    ) -> Verification | None:
        from automation.browser import session

        if not session.running:
            return None
        try:
            url = session.page.url
        except RuntimeError:
            return None
        engine = str(params.get("engine", "google"))
        ok = engine.split(".")[0] in url or "search" in url or "results" in url
        return Verification(
            verdict=VerificationVerdict.PASS if ok else VerificationVerdict.UNCERTAIN,
            confidence=0.85 if ok else 0.4,
            evidence=f"current URL is {url}",
            reasoning="checked that the results page loaded",
        )

    async def _verify_browser_extract_results(
        self, params: dict[str, Any], data: dict[str, Any], obs: Observation | None
    ) -> Verification | None:
        count = int(data.get("count") or 0)
        return Verification(
            verdict=VerificationVerdict.PASS if count > 0 else VerificationVerdict.FAIL,
            confidence=0.95,
            evidence=f"{count} results extracted",
            reasoning="counted the extracted results",
        )

    async def _verify_focus_application(
        self, params: dict[str, Any], data: dict[str, Any], obs: Observation | None
    ) -> Verification | None:
        from automation.applications import resolve_application

        app = resolve_application(str(params.get("name", "")))
        if app is None:
            return None
        active = await observer.active_window()
        haystack = f"{active.title} {active.process_name}".lower()
        ok = app.key in haystack or (
            app.definition is not None
            and any(h in haystack for h in app.definition.window_hints + app.definition.process_hints)
        )
        return Verification(
            verdict=VerificationVerdict.PASS if ok else VerificationVerdict.FAIL,
            confidence=0.9,
            evidence=f"foreground is '{active.title}' ({active.process_name})",
            reasoning="checked the foreground window",
        )


verifier = Verifier()
