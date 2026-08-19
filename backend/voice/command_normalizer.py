"""Repair predictable speech-recognition damage before planning.

Recognisers mangle short proper nouns far more than ordinary words: "chrome"
comes back as "crow", "vs code" as "the s code". Correcting those is the
difference between a working voice command and a confusing failure.

The rule that makes this safe: corrections may only ever rewrite a token into a
**known application or navigation noun**. Nothing here can introduce or alter a
verb, a path, or a target. A mishearing can therefore change *which app* is
opened — recoverable and visible — but can never turn a harmless sentence into
a destructive one. Utterances containing a sensitive verb are additionally left
completely untouched, so "delete" is always the word the user actually said.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

#: Misheard forms → the application noun they almost certainly meant. Values
#: are nouns only; adding a verb here would break the safety property above.
_APP_CORRECTIONS: dict[str, str] = {
    "crow": "chrome",
    "chrom": "chrome",
    "chrone": "chrome",
    "krome": "chrome",
    "cromb": "chrome",
    "note pad": "notepad",
    "notepad plus": "notepad",
    "calc": "calculator",
    "calculater": "calculator",
    "vs code": "vscode",
    "the s code": "vscode",
    "vias code": "vscode",
    "visual studio code": "vscode",
    "file explore": "file explorer",
    "windows explore": "file explorer",
    "power shell": "powershell",
    "edge browser": "edge",
    "fire fox": "firefox",
}

#: Spoken forms that mean "stop what you are doing right now".
_STOP_PHRASES: frozenset[str] = frozenset(
    {
        "stop", "stop nexus", "nexus stop", "stop it", "stop now",
        "cancel", "cancel that", "abort", "halt", "never mind", "nevermind",
        "forget it", "quit", "emergency stop",
    }
)

#: If any of these appear, the utterance is left byte-for-byte alone. Guessing
#: at a destructive sentence is exactly the failure mode worth preventing.
_SENSITIVE = re.compile(
    r"\b(delete|remove|erase|uninstall|format|shutdown|shut\s+down|restart|reboot|"
    r"kill|terminate|purchase|buy|pay|send|transfer|install|disable|password|"
    r"credential|sudo|admin)\b",
    re.I,
)


@dataclass
class NormalisedCommand:
    text: str
    original: str
    corrections: list[tuple[str, str]] = field(default_factory=list)
    is_stop: bool = False
    sensitive: bool = False

    @property
    def changed(self) -> bool:
        return self.text != self.original

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "original": self.original,
            "changed": self.changed,
            "corrections": [{"from": a, "to": b} for a, b in self.corrections],
            "is_stop": self.is_stop,
            "sensitive": self.sensitive,
        }


def is_stop_command(text: str) -> bool:
    """True when the utterance is an instruction to halt, not a task."""
    cleaned = re.sub(r"[^\w\s]", "", (text or "").strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned in _STOP_PHRASES


def normalise(text: str) -> NormalisedCommand:
    """Clean an utterance for the planner without changing what it asks for."""
    original = (text or "").strip()
    if not original:
        return NormalisedCommand(text="", original="")

    if is_stop_command(original):
        return NormalisedCommand(text=original, original=original, is_stop=True)

    # Sensitive utterances pass through verbatim; the policy engine and the
    # confirmation prompt then work from the user's exact words.
    if _SENSITIVE.search(original):
        return NormalisedCommand(text=original, original=original, sensitive=True)

    working = re.sub(r"\s+", " ", original)
    corrections: list[tuple[str, str]] = []

    # Longest phrases first, so "visual studio code" wins over "vs code".
    for wrong in sorted(_APP_CORRECTIONS, key=len, reverse=True):
        right = _APP_CORRECTIONS[wrong]
        pattern = re.compile(rf"\b{re.escape(wrong)}\b", re.I)
        if pattern.search(working):
            working = pattern.sub(right, working)
            corrections.append((wrong, right))

    # Recognisers often end a command with a stray period or filler.
    working = re.sub(r"^(?:um+|uh+|er+)[\s,]+", "", working, flags=re.I).strip()

    return NormalisedCommand(text=working, original=original, corrections=corrections)
