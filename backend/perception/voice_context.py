"""Contextual voice commands (phase 16, step 16.6).

    "Open Chrome."      -> a complete request
    "Search for NVIDIA" -> a request that only means something after the first

Speech is elliptical in a way typing is not. People say "close it", "do that
again", "now search for NVIDIA" and expect the machine to hold the thread. This
module holds it — and holds it *narrowly*, because the failure mode of guessing
what "it" meant is an action against the wrong application.

Three things it does, and nothing else:

**Carries the application forward.** After a command that ended with Chrome in
the foreground, a follow-up that names no application is given that one as a
context hint. A hint, not a rewrite: the planner still decides, and the hint is
labelled as coming from the previous turn.

**Resolves explicit repetition.** "Do that again" is expanded to the previous
command's own words, which is the one case where the antecedent is unambiguous.

**Refuses when there is no antecedent.** "Close it" with nothing behind it is
returned unresolved with a reason, so the caller asks rather than acts. A
follow-up whose reference cannot be filled is not passed through with the
pronoun left in it and hope.

The window is deliberately short. A reference more than a few minutes old is
not a reference, it is a coincidence, and treating it as one would let a
command from before lunch steer a command after it.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("nexus.perception.voice_context")

#: How long a turn may be referred back to. Beyond this the thread is cold.
CONTEXT_TTL_SECONDS = 300.0

#: How many turns are remembered. Small: this is a conversational thread, not
#: a history store -- `memory.conversation` already owns that.
MAX_TURNS = 8

#: Phrases that mean "the previous command, again".
_REPEAT = re.compile(
    r"^\s*(?:do\s+(?:it|that|this)\s+again|again|repeat(?:\s+that|\s+it)?|"
    r"same\s+again|once\s+more)\s*[.!]?\s*$",
    re.I,
)

#: A reference to something established earlier, with no noun of its own.
_DANGLING = re.compile(
    r"\b(it|that|this|there|them|those|the\s+same\s+one)\b", re.I
)

#: Openers that mark a continuation rather than a fresh request.
_CONTINUATION = re.compile(
    r"^\s*(?:and\s+|then\s+|now\s+|also\s+|after\s+that\s*,?\s*)+", re.I
)

#: A command that names its own application does not need the previous one.
_NAMES_APP = re.compile(
    r"\b(chrome|edge|firefox|notepad|explorer|calculator|word|excel|outlook|"
    r"terminal|powershell|vs\s?code|visual\s+studio|browser|file\s+explorer)\b",
    re.I,
)


@dataclass
class Turn:
    """One completed request, as something a follow-up can refer back to."""

    command: str
    application: str = ""
    execution_id: str = ""
    succeeded: bool = False
    source: str = "voice"
    at: float = field(default_factory=time.time)

    @property
    def age_seconds(self) -> float:
        return max(0.0, time.time() - self.at)

    @property
    def fresh(self) -> bool:
        return self.age_seconds <= CONTEXT_TTL_SECONDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command[:200],
            "application": self.application,
            "execution_id": self.execution_id,
            "succeeded": self.succeeded,
            "source": self.source,
            "age_seconds": round(self.age_seconds, 1),
        }


@dataclass
class ResolvedCommand:
    """What to run, and what of it came from context rather than the speaker."""

    text: str
    #: False when a reference could not be filled. The caller must ask, not act.
    resolved: bool = True
    used_context: bool = False
    #: A short, labelled note for the planner. Never invented facts.
    hint: str = ""
    application: str = ""
    reason: str = ""
    #: What the resolution was based on, for the UI and the audit trail.
    antecedent: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "resolved": self.resolved,
            "used_context": self.used_context,
            "hint": self.hint,
            "application": self.application,
            "reason": self.reason,
            "antecedent": self.antecedent,
        }


class ConversationalContext:
    """The last few completed turns, and what a follow-up may take from them."""

    def __init__(self) -> None:
        self._turns: list[Turn] = []
        self._lock = threading.Lock()

    # -- recording ------------------------------------------------------
    def record(
        self,
        command: str,
        *,
        application: str = "",
        execution_id: str = "",
        succeeded: bool = False,
        source: str = "voice",
    ) -> None:
        if not (command or "").strip():
            return
        with self._lock:
            self._turns.append(
                Turn(
                    command=command.strip()[:400],
                    application=application,
                    execution_id=execution_id,
                    succeeded=succeeded,
                    source=source,
                )
            )
            if len(self._turns) > MAX_TURNS:
                del self._turns[: len(self._turns) - MAX_TURNS]

    def last(self) -> Turn | None:
        with self._lock:
            for turn in reversed(self._turns):
                if turn.fresh:
                    return turn
        return None

    def turns(self) -> list[dict[str, Any]]:
        with self._lock:
            return [t.to_dict() for t in self._turns if t.fresh]

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()

    # -- resolution -----------------------------------------------------
    def resolve(self, command: str) -> ResolvedCommand:
        """Fill in what a spoken follow-up left out, or say that it cannot be."""
        text = (command or "").strip()
        if not text:
            return ResolvedCommand(text="", resolved=False, reason="nothing was said")

        previous = self.last()
        stripped = _CONTINUATION.sub("", text).strip()
        continuation = stripped != text and bool(stripped)
        if continuation:
            text = stripped

        # "Do that again" -- the one unambiguous back-reference.
        if _REPEAT.match(text):
            if previous is None:
                return ResolvedCommand(
                    text=text,
                    resolved=False,
                    reason="there is no previous command to repeat",
                )
            return ResolvedCommand(
                text=previous.command,
                used_context=True,
                application=previous.application,
                hint=f"Repeating the previous command: '{previous.command[:120]}'.",
                antecedent=previous.to_dict(),
                reason="expanded to the previous command",
            )

        dangling = bool(_DANGLING.search(text))
        if dangling and previous is None:
            return ResolvedCommand(
                text=text,
                resolved=False,
                reason=(
                    "this refers to something earlier, but there is no recent "
                    "command to refer to"
                ),
            )

        # A follow-up that names no application inherits the last one. Stated
        # as provenance so the planner can weigh it, not spliced into the words.
        if previous is not None and not _NAMES_APP.search(text):
            if dangling or continuation or previous.application:
                application = previous.application
                hint_parts = [
                    f"The previous command was '{previous.command[:120]}'"
                    + (" and it succeeded." if previous.succeeded else " and it did not succeed.")
                ]
                if application:
                    hint_parts.append(
                        f"The application involved was {application}. "
                        "Continue in it unless this command names another."
                    )
                return ResolvedCommand(
                    text=text,
                    used_context=True,
                    application=application,
                    hint=" ".join(hint_parts),
                    antecedent=previous.to_dict(),
                    reason="carried context forward from the previous command",
                )

        return ResolvedCommand(text=text, reason="a self-contained command")


context = ConversationalContext()
