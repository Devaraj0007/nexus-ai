"""Asking the user, well.

Two separate jobs that are easy to conflate:

**When to ask.** Guessing is only cheap when being wrong is cheap. "Open the
project" with three candidate folders is a coin flip that opens the wrong thing;
a low-confidence classification of a destructive request is worse. Both should
stop and ask. A confident single-candidate request should not — an agent that
checks in constantly is as unusable as one that guesses wildly.

**How to ask.** Phase 7.14 is blunt about this, and it is right:

    bad:  "I have encountered an ambiguity concerning your requested task."
    good: "Which project should I open?"

So the phrasing rules are enforced by code, not by hoping the model complies:
questions are short, concrete, end in a question mark, and never narrate the
agent's internal state. `phrase()` is the only way a question leaves this
module, and `is_concise()` is the check the tests hold it to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

#: Below this, the classifier does not really know what was asked.
LOW_CONFIDENCE = 0.45

#: A question longer than this has stopped being a question and started being
#: an explanation.
MAX_QUESTION_CHARS = 120

MAX_OPTIONS = 5

#: Hedging and self-narration. None of it helps the user answer.
_WAFFLE = re.compile(
    r"\b(i have encountered|it appears that|i am unable to determine|"
    r"there (?:is|seems to be) an? ambiguity|due to insufficient|"
    r"i would like to clarify|please be advised|in order to proceed|"
    r"my (?:analysis|reasoning|internal))\b",
    re.I,
)


@dataclass
class Clarification:
    """A question to put to the user, and why it is being asked."""

    question: str
    reason: str = ""
    options: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"question": self.question, "reason": self.reason, "options": self.options}


def is_concise(question: str) -> bool:
    """The bar every question this module emits has to clear."""
    text = (question or "").strip()
    if not text or len(text) > MAX_QUESTION_CHARS:
        return False
    if not text.endswith("?"):
        return False
    return not _WAFFLE.search(text)


def phrase(question: str, *, fallback: str = "What would you like me to do?") -> str:
    """Force a question into the house style.

    Trims narration, keeps the actual interrogative, and falls back rather than
    emitting something unanswerable. Truncation is by sentence, never mid-word:
    half a question is worse than a generic one.
    """
    text = " ".join((question or "").split())
    if not text:
        return fallback

    # Keep only the part that is actually a question.
    sentences = re.split(r"(?<=[.?!])\s+", text)
    questions = [s for s in sentences if s.rstrip().endswith("?")]
    if questions:
        text = min(questions, key=len)

    text = _WAFFLE.sub("", text).strip(" ,.;:")
    if not text:
        return fallback
    if not text.endswith("?"):
        text = text.rstrip(".!") + "?"
    text = text[0].upper() + text[1:] if text else text

    return text if is_concise(text) else fallback


def choose_from(subject: str, candidates: list[str]) -> Clarification:
    """Ask which of several candidates was meant."""
    options = [str(c).strip() for c in candidates if str(c).strip()][:MAX_OPTIONS]
    noun = (subject or "one").strip()

    if not options:
        return Clarification(
            question=phrase(f"Which {noun} do you mean?"),
            reason=f"no candidate {noun} was found",
        )
    if len(options) == 1:
        # Not ambiguous. Confirm rather than interrogate.
        return Clarification(
            question=phrase(f"Do you mean {options[0]}?"),
            reason=f"one candidate {noun}",
            options=options,
        )

    return Clarification(
        question=phrase(f"Which {noun} do you mean?"),
        reason=f"{len(options)} candidates matched",
        options=options,
    )


def for_low_confidence(goal: str, confidence: float) -> Clarification:
    """The request was understood badly enough that acting would be a guess."""
    target = (goal or "").strip().rstrip(".?")
    question = f"Did you mean {target}?" if target else "What would you like me to do?"
    return Clarification(
        question=phrase(question),
        reason=f"intent confidence was {confidence:.2f}",
    )


def needs_clarification(
    *,
    goal: str,
    confidence: float,
    threshold: float = LOW_CONFIDENCE,
) -> Clarification | None:
    """Whether to stop and ask before planning.

    Confidence of exactly 0 means the classifier declined to score itself rather
    than scoring itself badly — treated as no signal, not as certain failure,
    because the fast path and several providers leave it unset.
    """
    if confidence <= 0.0 or confidence >= threshold:
        return None
    return for_low_confidence(goal, confidence)
