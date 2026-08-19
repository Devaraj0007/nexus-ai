"""The Nexus error catalog (phase 10.11).

Errors in this codebase were previously whatever exception happened to escape:
`AIUnavailable`, `ToolError`, `PolicyViolation`, plus bare `RuntimeError` in a
few places. Each is reasonable on its own, and together they gave the frontend
no way to answer two questions it genuinely needs answered — *is this worth
retrying* and *what do I tell the user*.

So every Nexus error now carries four things:

``code``
    A stable identifier the UI and the logs can match on. Not the message:
    messages get rewritten, and a log filter that breaks when someone improves
    an error string is worse than no filter.
``message``
    The engineer's version, with the detail needed to debug.
``recoverable``
    Whether retrying could plausibly work. A network blip is; a policy refusal
    is emphatically not, and marking it so is what stops a retry loop from
    grinding against the security layer.
``user_message``
    What a person should be told, in a sentence, without internals.

The existing exception types are *wrapped*, not replaced — `security` and
`automation` keep raising what they always raised, and `from_exception` maps
them. Rewriting those call sites would have been a large change to working,
security-critical code for a taxonomy's sake.
"""

from __future__ import annotations

from typing import Any


class NexusError(Exception):
    """Base class for everything Nexus raises on purpose."""

    code = "nexus_error"
    recoverable = False
    default_user_message = "Something went wrong."

    def __init__(
        self,
        message: str = "",
        *,
        recoverable: bool | None = None,
        user_message: str = "",
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message or self.default_user_message)
        self.message = message or self.default_user_message
        if recoverable is not None:
            self.recoverable = recoverable
        self.user_message = user_message or self.default_user_message
        self.detail = detail or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "recoverable": self.recoverable,
            "user_message": self.user_message,
            "detail": self.detail,
        }


class AIError(NexusError):
    code = "ai_error"
    recoverable = True
    default_user_message = "The AI service could not be reached. Simple commands still work."


class PlanningError(NexusError):
    code = "planning_error"
    recoverable = True
    default_user_message = "I could not work out how to do that. Try rephrasing it."


class ToolError(NexusError):
    code = "tool_error"
    recoverable = True
    default_user_message = "That action did not complete."


class AutomationError(NexusError):
    code = "automation_error"
    recoverable = True
    default_user_message = "I could not control the application."


class BrowserError(NexusError):
    code = "browser_error"
    recoverable = True
    default_user_message = "The browser did not respond as expected."


class VisionError(NexusError):
    code = "vision_error"
    recoverable = True
    default_user_message = "I could not read the screen clearly."


class VoiceError(NexusError):
    code = "voice_error"
    recoverable = True
    default_user_message = "I could not hear or speak just now."


class PermissionError_(NexusError):
    """Named with a trailing underscore: shadowing the builtin in a codebase
    that also catches OS permission errors would be a genuine hazard."""

    code = "permission_denied"
    recoverable = False
    default_user_message = "That needed your approval and it was not given."


class PolicyError(NexusError):
    code = "policy_blocked"
    recoverable = False
    default_user_message = "That action is not allowed by the security policy."


class MemoryError_(NexusError):
    code = "memory_error"
    recoverable = True
    default_user_message = "I could not read or write my memory."


class VerificationError(NexusError):
    code = "verification_failed"
    recoverable = True
    default_user_message = "I could not confirm that worked."


class ConfigError(NexusError):
    code = "config_error"
    recoverable = False
    default_user_message = "Nexus is not configured correctly."


#: Existing exception class names -> catalog entry. Matched by name so this
#: table does not have to import the modules it describes, which would create
#: import cycles between `app`, `security` and `automation`.
_BY_NAME: dict[str, type[NexusError]] = {
    "AIUnavailable": AIError,
    "AIResponseError": AIError,
    "PlanningError": PlanningError,
    "ToolError": ToolError,
    "ToolNotFound": ToolError,
    "PolicyViolation": PolicyError,
    "WriteRejected": MemoryError_,
    "TimeoutError": ToolError,
    "asyncio.TimeoutError": ToolError,
    "FileNotFoundError": AutomationError,
    "PermissionError": PermissionError_,
    "OSError": AutomationError,
}


def from_exception(exc: BaseException) -> NexusError:
    """Map any exception onto the catalog.

    Unknown exception types become a non-recoverable `NexusError` rather than a
    recoverable one: retrying something we do not understand is how a loop
    starts.
    """
    if isinstance(exc, NexusError):
        return exc

    entry = _BY_NAME.get(type(exc).__name__)
    if entry is None:
        return NexusError(
            f"{type(exc).__name__}: {exc}"[:400],
            recoverable=False,
            detail={"exception": type(exc).__name__},
        )

    return entry(
        f"{type(exc).__name__}: {exc}"[:400],
        detail={"exception": type(exc).__name__},
    )


def catalog() -> list[dict[str, Any]]:
    """Every error type, for the docs and the developer view."""
    types: list[type[NexusError]] = [
        NexusError, AIError, PlanningError, ToolError, AutomationError, BrowserError,
        VisionError, VoiceError, PermissionError_, PolicyError, MemoryError_,
        VerificationError, ConfigError,
    ]
    return [
        {
            "code": t.code,
            "class": t.__name__,
            "recoverable": t.recoverable,
            "user_message": t.default_user_message,
        }
        for t in types
    ]
