"""Emergency stop.

One call that puts Nexus back into a safe idle state from anywhere: no task
running, no key held, no browser driving, no microphone open, no permission
prompt left dangling.

This composes the existing subsystems rather than reimplementing any of them.
Every step is independent — a failure in one must not prevent the rest from
running, because the whole point of a stop button is that it always works.
"""

from __future__ import annotations

import logging
from typing import Any

from agent.graph import runtime
from automation.browser import session as browser_session
from automation.keyboard import release_all_keys
from security.audit import AuditEvent, audit
from security.permissions import permission_broker

log = logging.getLogger("nexus.emergency")


async def emergency_stop(reason: str = "operator requested stop") -> dict[str, Any]:
    """Halt everything Nexus is doing and report what was actually stopped."""
    stopped: dict[str, Any] = {}
    errors: list[str] = []

    async def attempt(name: str, coro) -> None:  # noqa: ANN001
        try:
            stopped[name] = await coro
        except Exception as exc:  # noqa: BLE001 - one failure must not block the rest
            log.warning("emergency stop: %s failed: %s", name, exc)
            errors.append(f"{name}: {exc}")
            stopped[name] = None

    # Tasks first: stop new actions being issued before tearing down what they use.
    await attempt("tasks_cancelled", runtime.cancel_all())
    # Phase 15: the kernel is a second source of actions and has to be stopped
    # by the same button. Imported lazily so the stop path does not depend on
    # the kernel's import graph being healthy.
    await attempt("kernel_cancelled", _stop_kernel(reason))
    # A modifier left held would corrupt every later keystroke.
    await attempt("keys_released", release_all_keys())
    await attempt("permissions_cleared", permission_broker.cancel_all())
    await attempt("browser_stopped", _stop_browser())
    await attempt("voice_stopped", _stop_voice())

    audit.record(
        AuditEvent.SYSTEM,
        message=f"Emergency stop: {reason}",
        detail={k: v for k, v in stopped.items()},
    )
    log.warning("EMERGENCY STOP — %s | %s", reason, stopped)

    return {"stopped": True, "reason": reason, "detail": stopped, "errors": errors}


async def _stop_kernel(reason: str) -> int:
    from kernel.core import kernel

    return await kernel.cancel_all(reason=reason)


async def _stop_browser() -> bool:
    await browser_session.stop()
    return True


async def _stop_voice() -> bool:
    # Imported lazily: the voice agent pulls in audio devices, and the stop path
    # must stay usable even on a machine where that import would fail.
    from voice.voice_agent import voice_agent

    await voice_agent.stop_listening()
    return True
