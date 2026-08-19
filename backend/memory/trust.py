"""Trust levels for everything Nexus remembers.

Memory is an instruction channel. Anything that ends up in the planner's
context can steer the next plan, so "where did this come from" has to travel
with the content itself rather than being inferred at read time.

Five levels, most trusted first:

``SYSTEM``
    The prompts and policies shipped with Nexus. Never writable at runtime.
``TRUSTED``
    Facts the runtime itself established — a tool result the executor observed,
    a verified file path. Written by backend code, never by a model.
``USER_APPROVED``
    Content the human explicitly handed over: a document they asked Nexus to
    read, a preference they set.
``UNTRUSTED``
    Anything a model produced: summaries, reasoning, inferred strategies.
``EXTERNAL``
    The open world — web pages, OCR, clipboard, file contents.

The two rules that matter, both enforced here rather than by convention:

1. **A model can never write above** :data:`AI_WRITE_CEILING`. Its own output
   cannot come back on the next turn wearing the runtime's authority.
2. **Nothing below** :data:`INSTRUCTION_SAFE_FLOOR` **reaches the planner
   unfenced.** Retrieval wraps it as data (see `memory.retrieval`).
"""

from __future__ import annotations

from enum import Enum

from security.audit import AuditEvent, audit
from security.input_sanitizer import scan_for_injection

MAX_RECORD_CHARS = 20_000


class TrustLevel(str, Enum):
    SYSTEM = "system"
    TRUSTED = "trusted"
    USER_APPROVED = "user_approved"
    UNTRUSTED = "untrusted"
    EXTERNAL = "external"


class Origin(str, Enum):
    """Who is asking for the write. Not the same as how far it is trusted."""

    RUNTIME = "runtime"  # backend code, from a verified observation
    USER = "user"  # the human, explicitly
    MODEL = "model"  # anything the AI produced
    EXTERNAL = "external"  # web, OCR, clipboard, files


_RANK: dict[TrustLevel, int] = {
    TrustLevel.SYSTEM: 4,
    TrustLevel.TRUSTED: 3,
    TrustLevel.USER_APPROVED: 2,
    TrustLevel.UNTRUSTED: 1,
    TrustLevel.EXTERNAL: 0,
}

#: The highest level a model or external content may ever be stored at.
AI_WRITE_CEILING = TrustLevel.UNTRUSTED

#: At or above this, content may be given to the planner as plain context.
#: Below it, retrieval must fence it as data.
INSTRUCTION_SAFE_FLOOR = TrustLevel.USER_APPROVED


class WriteRejected(Exception):
    """A memory write violated the write policy and was refused."""


def rank(level: TrustLevel) -> int:
    return _RANK.get(level, 0)


def at_least(level: TrustLevel, floor: TrustLevel) -> bool:
    return rank(level) >= rank(floor)


def must_fence(level: TrustLevel) -> bool:
    """True when this content has to be wrapped before a model sees it."""
    return not at_least(level, INSTRUCTION_SAFE_FLOOR)


def ceiling_for(origin: Origin) -> TrustLevel:
    """The most trust a writer of this origin can ever confer."""
    if origin is Origin.RUNTIME:
        return TrustLevel.TRUSTED
    if origin is Origin.USER:
        return TrustLevel.USER_APPROVED
    return AI_WRITE_CEILING


def check_write(
    *,
    level: TrustLevel,
    origin: Origin,
    content: str,
) -> tuple[bool, str]:
    """Decide whether this write is allowed. Returns (allowed, reason).

    Deliberately boring and total — every rejection path names the rule it
    broke, because a silently dropped memory write is indistinguishable from a
    working one until a plan goes wrong.
    """
    if level is TrustLevel.SYSTEM:
        return False, "SYSTEM memory ships with Nexus and is not writable at runtime"

    allowed_ceiling = ceiling_for(origin)
    if not at_least(allowed_ceiling, level):
        return (
            False,
            f"{origin.value} content cannot be stored at {level.value}; "
            f"the ceiling for this origin is {allowed_ceiling.value}",
        )

    if len(content) > MAX_RECORD_CHARS:
        return False, f"record is {len(content)} chars, over the {MAX_RECORD_CHARS} limit"

    # A record that will be read *unfenced* must not contain text shaped like
    # instructions — that is exactly the poisoning path this level protects.
    if not must_fence(level):
        findings = scan_for_injection(content)
        if findings:
            return (
                False,
                f"content carries instruction-shaped text ({', '.join(findings)}) "
                f"and cannot be stored at {level.value}",
            )

    return True, ""


def enforce_write(
    *,
    level: TrustLevel,
    origin: Origin,
    content: str,
    what: str = "memory record",
) -> None:
    """`check_write`, but raising and audited. Use at every persistence point."""
    allowed, reason = check_write(level=level, origin=origin, content=content)
    if allowed:
        return
    audit.record(
        AuditEvent.SECURITY_CHECK_BLOCKED,
        message=f"memory write refused: {what}",
        detail={"trust": level.value, "origin": origin.value, "reason": reason},
    )
    raise WriteRejected(reason)
