"""Visual target resolution (phase 16, step 16.3).

    "Click the blue Login button."

Three constraints in one sentence: a colour, a label and a control type. This
module decides which thing on screen satisfies all three, using text, visual
appearance, bounds, application context and the accessibility tree — and,
crucially, decides when the evidence does not single one out.

That last part is the whole reason the module exists. A targeting system that
always returns its best guess will eventually click the wrong thing with
confidence, and a click is not undoable. So the outcome is one of four states,
and only one of them is a target:

    RESOLVED        one candidate, with enough evidence
    AMBIGUOUS       several candidates, none distinguishable — do not execute
    LOW_CONFIDENCE  a candidate, but the evidence is too thin to act on
    NOT_FOUND       nothing matched

Ambiguity is not resolved by picking the first, the topmost or the largest.
Those are all ways of guessing while looking decisive.

Colour matching is real measurement, not inference: when the query names a
colour, the candidate's own pixels are sampled from the evidence screenshot and
compared in HSV. When the screenshot or OpenCV is unavailable, the colour
constraint is reported as *unverified* and the candidate is not credited for
it — an unchecked constraint must never read as a satisfied one.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from perception.screen import ScreenUnderstanding, UnderstoodElement, understand
from vision.element_detector import score as text_score
from vision.schemas import ElementKind

log = logging.getLogger("nexus.perception.targets")

#: A candidate must reach this before it can be acted on at all.
MIN_TARGET_CONFIDENCE = 0.45

#: Two candidates closer than this are not distinguishable by this evidence.
AMBIGUITY_MARGIN = 0.08

#: How much each modality is trusted as a source of "this is a control".
_SOURCE_WEIGHT = {"uia": 1.0, "ocr": 0.8, "vision": 0.45}

#: Words in a query that name a control type.
_KIND_WORDS: dict[str, ElementKind] = {
    "button": ElementKind.BUTTON,
    "link": ElementKind.LINK,
    "field": ElementKind.INPUT,
    "input": ElementKind.INPUT,
    "box": ElementKind.INPUT,
    "textbox": ElementKind.INPUT,
    "checkbox": ElementKind.CHECKBOX,
    "menu": ElementKind.MENU,
    "tab": ElementKind.TAB,
    "icon": ElementKind.ICON,
    "table": ElementKind.TABLE,
    "dialog": ElementKind.DIALOG,
    "list": ElementKind.LIST,
}

#: Hue ranges in OpenCV's 0..179 space, plus the achromatic cases.
_HUES: dict[str, tuple[int, int]] = {
    "red": (0, 10),
    "orange": (11, 24),
    "yellow": (25, 35),
    "green": (36, 85),
    "cyan": (86, 100),
    "blue": (101, 130),
    "purple": (131, 150),
    "pink": (151, 170),
}
_ACHROMATIC = ("black", "white", "grey", "gray")

_COLOUR_WORDS = frozenset(list(_HUES) + list(_ACHROMATIC))


class Resolution(str, Enum):
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    LOW_CONFIDENCE = "low_confidence"
    NOT_FOUND = "not_found"


@dataclass
class Candidate:
    """One thing on screen that might be what was asked for, and why."""

    element: UnderstoodElement
    score: float = 0.0
    #: Constraint name -> what checking it produced.
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "element": self.element.to_dict(),
            "score": round(self.score, 3),
            "evidence": self.evidence,
        }


@dataclass
class TargetResolution:
    """The answer, including the answer 'I cannot tell'."""

    status: Resolution
    query: str = ""
    target: UnderstoodElement | None = None
    confidence: float = 0.0
    candidates: list[Candidate] = field(default_factory=list)
    reason: str = ""
    application: str = ""
    constraints: dict[str, Any] = field(default_factory=dict)

    @property
    def actionable(self) -> bool:
        """Whether a caller may act on this. The only safe thing to branch on."""
        return self.status is Resolution.RESOLVED and self.target is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "query": self.query,
            "target": self.target.to_dict() if self.target else None,
            "confidence": round(self.confidence, 3),
            "candidates": [c.to_dict() for c in self.candidates[:5]],
            "reason": self.reason,
            "application": self.application,
            "constraints": self.constraints,
            "actionable": self.actionable,
            "untrusted": True,
        }


def parse_constraints(query: str) -> dict[str, Any]:
    """Pull the colour, the control type and the label out of a request."""
    words = re.findall(r"[a-z0-9']+", (query or "").lower())
    colour = next((w for w in words if w in _COLOUR_WORDS), "")
    kind: ElementKind | None = None
    for word in words:
        if word in _KIND_WORDS:
            kind = _KIND_WORDS[word]
            break
    label_words = [
        w for w in words if w not in _COLOUR_WORDS and w not in _KIND_WORDS
        and w not in {"the", "a", "an", "click", "press", "tap", "on", "in", "at"}
    ]
    return {
        "colour": colour,
        "kind": kind.value if kind else "",
        "label": " ".join(label_words).strip(),
    }


def _sample_colour(screenshot: str, region: list[int]) -> str:
    """The dominant colour name of a region, or "" when it cannot be measured."""
    if not screenshot:
        return ""
    try:
        import cv2  # type: ignore
        import numpy  # type: ignore

        from vision import processor

        patch = processor.crop(screenshot, tuple(region))  # type: ignore[arg-type]
        if patch is None or patch.size == 0:
            return ""
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        hue = float(numpy.median(hsv[:, :, 0]))
        saturation = float(numpy.median(hsv[:, :, 1]))
        value = float(numpy.median(hsv[:, :, 2]))
    except Exception as exc:  # noqa: BLE001 - colour is a bonus signal
        log.debug("colour sampling failed: %s", exc)
        return ""

    if saturation < 40:
        if value < 60:
            return "black"
        if value > 200:
            return "white"
        return "grey"
    for name, (low, high) in _HUES.items():
        if low <= hue <= high:
            return name
    return ""


def _colour_matches(wanted: str, measured: str) -> bool:
    if not wanted or not measured:
        return False
    if wanted in {"grey", "gray"} and measured in {"grey", "gray"}:
        return True
    return wanted == measured


def _score(
    element: UnderstoodElement,
    constraints: dict[str, Any],
    understanding: ScreenUnderstanding,
) -> Candidate:
    """Score one element against every constraint, recording each check."""
    evidence: dict[str, Any] = {}

    label = str(constraints.get("label") or "")
    text = text_score(label, element.text) if label else 0.0
    evidence["text"] = {"query": label, "candidate": element.text, "score": round(text, 3)}

    wanted_kind = str(constraints.get("kind") or "")
    if wanted_kind:
        matched = element.kind.value == wanted_kind
        evidence["kind"] = {"wanted": wanted_kind, "actual": element.kind.value, "match": matched}
    else:
        matched = None

    wanted_colour = str(constraints.get("colour") or "")
    colour_match: bool | None = None
    if wanted_colour:
        measured = _sample_colour(understanding.screenshot, element.region)
        if measured:
            colour_match = _colour_matches(wanted_colour, measured)
            evidence["colour"] = {
                "wanted": wanted_colour, "measured": measured, "match": colour_match
            }
        else:
            # Unverified is not satisfied. Recorded so the caller can see that
            # the constraint went unchecked rather than assume it passed.
            evidence["colour"] = {
                "wanted": wanted_colour, "measured": None, "match": None,
                "detail": "colour could not be measured from the evidence image",
            }

    weight = _SOURCE_WEIGHT.get(element.source, 0.5)
    evidence["source"] = {"source": element.source, "weight": weight}

    # Text carries the resolution; everything else adjusts it. An element with
    # no label cannot be targeted by name however well it matches otherwise.
    value = text * weight * (element.confidence if element.confidence else 1.0)

    if matched is True:
        value = min(1.0, value * 1.15)
    elif matched is False:
        # Not disqualifying: frameworks mislabel controls constantly. But a
        # "button" that is reported as a table cell is weaker evidence.
        value *= 0.7

    if colour_match is True:
        value = min(1.0, value * 1.2)
    elif colour_match is False:
        value *= 0.5

    if not element.enabled:
        value *= 0.4
        evidence["enabled"] = False

    if len(element.evidence) > 1:
        # Corroborated by more than one modality.
        value = min(1.0, value * 1.1)
        evidence["corroboration"] = element.evidence

    return Candidate(element=element, score=round(value, 4), evidence=evidence)


async def resolve_target(
    query: str,
    *,
    understanding: ScreenUnderstanding | None = None,
    kind: ElementKind | None = None,
    min_confidence: float = MIN_TARGET_CONFIDENCE,
) -> TargetResolution:
    """Find the one thing `query` names, or refuse to say which.

    Pass `understanding` to reuse a screen read you already have; otherwise the
    screen is read here, with OCR forced, because targeting is exactly the case
    where the extra hundred milliseconds is worth it.
    """
    constraints = parse_constraints(query)
    if kind is not None:
        constraints["kind"] = kind.value

    if understanding is None:
        understanding = await understand(include_ocr=True)

    if not constraints.get("label") and not constraints.get("kind"):
        return TargetResolution(
            status=Resolution.NOT_FOUND,
            query=query,
            reason="the request names nothing to look for",
            application=understanding.application,
            constraints=constraints,
        )

    scored = [
        _score(element, constraints, understanding)
        for element in understanding.elements
        if element.actionable
    ]
    scored = [c for c in scored if c.score > 0.0]
    scored.sort(key=lambda c: c.score, reverse=True)

    if not scored:
        return TargetResolution(
            status=Resolution.NOT_FOUND,
            query=query,
            candidates=[],
            reason=(
                f"nothing matching '{query}' is visible in "
                f"{understanding.application or 'the foreground window'}"
            ),
            application=understanding.application,
            constraints=constraints,
        )

    best = scored[0]
    runner_up = scored[1] if len(scored) > 1 else None

    if best.score < min_confidence:
        return TargetResolution(
            status=Resolution.LOW_CONFIDENCE,
            query=query,
            candidates=scored[:5],
            confidence=best.score,
            reason=(
                f"the best match scored {best.score:.2f}, below the "
                f"{min_confidence:.2f} needed to act"
            ),
            application=understanding.application,
            constraints=constraints,
        )

    if runner_up is not None and (best.score - runner_up.score) < AMBIGUITY_MARGIN:
        # Two things on screen answer to this description equally well. Acting
        # would be a coin flip against the user's desktop.
        return TargetResolution(
            status=Resolution.AMBIGUOUS,
            query=query,
            candidates=scored[:5],
            confidence=best.score,
            reason=(
                f"'{best.element.text or 'an unlabelled element'}' and "
                f"'{runner_up.element.text or 'an unlabelled element'}' match "
                f"equally well ({best.score:.2f} vs {runner_up.score:.2f}); "
                "say which one you mean"
            ),
            application=understanding.application,
            constraints=constraints,
        )

    return TargetResolution(
        status=Resolution.RESOLVED,
        query=query,
        target=best.element,
        confidence=best.score,
        candidates=scored[:5],
        reason=(
            f"matched '{best.element.text}' via {best.element.source}"
            + (f" corroborated by {', '.join(best.element.evidence)}"
               if len(best.element.evidence) > 1 else "")
        ),
        application=understanding.application,
        constraints=constraints,
    )
