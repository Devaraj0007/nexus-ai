"""Multimodal fusion (phase 16, step 16.7).

    vision         a rectangle here
    OCR            the word "Submit" here
    accessibility  a ButtonControl named "Submit" here
    intent         the user said "click Submit"
    -------------------------------------------------------------
    result         a verified target

The value is not in combining the evidence — `perception.targets` already
scores a candidate against every constraint. The value is in stating *when the
combination is enough to act on*, and refusing when it is not.

The rule this module enforces: **pixels alone never verify a target.** A region
proposal with no label is a rectangle; OCR text with no structural control
under it is a word painted on a screen. Either can be produced by a hostile
page that draws a fake "Save" button over the real one. A target is verified
when a structural source names it, or when two independent modalities agree on
the same place — and when neither holds, the fused result says `verified:
False` with a reason, which the tool layer turns into a refusal rather than a
click.

Conflicts are reported, not resolved. If the accessibility tree says "Cancel"
where OCR reads "Confirm", that disagreement is the finding. Silently
preferring one would discard the only signal that something is wrong.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from perception.contracts import (
    Modality,
    MultimodalModel,
    PerceptionResult,
    registry,
)
from perception.screen import ScreenUnderstanding, UnderstoodElement, understand
from perception.targets import Resolution, TargetResolution, resolve_target

log = logging.getLogger("nexus.perception.fusion")

#: Sources that can say what a control *is*, rather than what it looks like.
STRUCTURAL_SOURCES = frozenset({"uia", "accessibility"})

#: How close two regions must be to count as the same place, in pixels.
SAME_PLACE_SLACK = 8


@dataclass
class FusedTarget:
    """One target, with every modality that spoke about it."""

    resolution: TargetResolution
    agreement: list[str] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    verified: bool = False
    reason: str = ""
    application: str = ""
    intent: str = ""

    @property
    def target(self) -> UnderstoodElement | None:
        return self.resolution.target

    @property
    def actionable(self) -> bool:
        """The only thing a caller may branch on before acting."""
        return self.verified and self.resolution.actionable

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "application": self.application,
            "resolution": self.resolution.to_dict(),
            "agreement": self.agreement,
            "conflicts": self.conflicts,
            "verified": self.verified,
            "actionable": self.actionable,
            "reason": self.reason,
            "untrusted": True,
        }


def _same_place(a: list[int], b: list[int]) -> bool:
    return all(abs(int(x) - int(y)) <= SAME_PLACE_SLACK for x, y in zip(a, b))


def _overlaps(a: list[int], b: list[int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _corroboration(
    target: UnderstoodElement, understanding: ScreenUnderstanding
) -> tuple[list[str], list[dict[str, Any]]]:
    """Which modalities support this element, and which disagree with it."""
    agreement = list(dict.fromkeys(target.evidence))
    conflicts: list[dict[str, Any]] = []

    for element in understanding.elements:
        if element is target:
            continue
        if not _overlaps(element.region, target.region):
            continue
        if element.source == target.source:
            continue

        # Two sources describing the same spot with different words is the
        # finding, and it is checked before agreement: an element that sits on
        # top of the target and reads something else is a contradiction, not
        # corroboration, however precisely the two rectangles line up.
        if (
            element.text
            and target.text
            and element.text.strip().lower() != target.text.strip().lower()
        ):
            conflicts.append(
                {
                    "source": element.source,
                    "reads": element.text[:80],
                    "expected": target.text[:80],
                    "region": element.region,
                }
            )
            continue

        if _same_place(element.region, target.region) or not element.text:
            if element.source not in agreement:
                agreement.append(element.source)

    return agreement, conflicts


class MultimodalFusion(MultimodalModel):
    """Combines single-modality results into one grounded statement."""

    name = "fusion.multimodal"
    version = "1"
    description = "Fuses accessibility, OCR, vision, computer state and intent"
    local = True

    @property
    def available(self) -> bool:
        return True

    async def fuse(
        self, results: list[PerceptionResult], *, goal: str = ""
    ) -> PerceptionResult:
        """Merge several perception results into one envelope.

        Text is concatenated per modality with its source kept, never blended
        into an anonymous blob: a caller must always be able to see which sense
        produced which sentence.
        """
        usable = [r for r in results if r.available]
        if not usable:
            reasons = "; ".join(r.reason for r in results if r.reason)[:300]
            return PerceptionResult.unavailable(
                Modality.MULTIMODAL,
                self.name,
                reasons or "no modality produced anything to fuse",
            )

        by_modality: dict[str, list[dict[str, Any]]] = {}
        confidences: list[float] = []
        for result in usable:
            entry = {
                "source": result.source,
                "confidence": result.confidence,
                "text": result.text()[:2000],
            }
            by_modality.setdefault(result.modality.value, []).append(entry)
            if result.confidence is not None:
                confidences.append(result.confidence)

        text = "\n\n".join(
            f"[{modality}:{entry['source']}] {entry['text']}"
            for modality, entries in by_modality.items()
            for entry in entries
            if entry["text"]
        )

        return PerceptionResult.of(
            Modality.MULTIMODAL,
            self.name,
            {
                "goal": goal,
                "text": text,
                "modalities": sorted(by_modality),
                "by_modality": by_modality,
            },
            # The mean of what was measured, or None when nothing measured any.
            confidence=(
                round(sum(confidences) / len(confidences), 3) if confidences else None
            ),
            metadata={
                "fused": len(usable),
                "unavailable": [
                    {"modality": r.modality.value, "source": r.source, "reason": r.reason}
                    for r in results
                    if not r.available
                ],
            },
        )


fusion = MultimodalFusion()
registry.register(fusion)


async def fuse_target(
    intent: str, *, understanding: ScreenUnderstanding | None = None
) -> FusedTarget:
    """Resolve what `intent` names, and say whether the evidence verifies it.

    This is the function the acting tools call. `actionable` is true only when
    a structural source named the target, or two independent modalities agree
    on the same place — and never when the only evidence is pixels.
    """
    if understanding is None:
        understanding = await understand(include_ocr=True)

    resolution = await resolve_target(intent, understanding=understanding)
    fused = FusedTarget(
        resolution=resolution,
        intent=intent,
        application=understanding.application,
    )

    if resolution.status is Resolution.AMBIGUOUS:
        fused.reason = resolution.reason
        return fused
    if not resolution.actionable or resolution.target is None:
        fused.reason = resolution.reason
        return fused

    target = resolution.target
    agreement, conflicts = _corroboration(target, understanding)
    fused.agreement = agreement
    fused.conflicts = conflicts

    if conflicts:
        # Two senses disagree about what is at that spot. Acting on either
        # reading would be picking a side in an unexplained contradiction.
        fused.verified = False
        fused.reason = (
            f"the accessibility tree and the pixels disagree about this control "
            f"({conflicts[0]['source']} reads '{conflicts[0]['reads']}'); "
            "not acting on contradictory evidence"
        )
        return fused

    structural = target.source in STRUCTURAL_SOURCES
    independent = len({s for s in agreement if s != "computer_state"}) >= 2

    if structural:
        fused.verified = True
        fused.reason = (
            f"the application itself reports a {target.kind.value} named "
            f"'{target.text}'"
            + (f", corroborated by {', '.join(agreement)}" if independent else "")
        )
        return fused

    if independent:
        fused.verified = True
        fused.reason = (
            f"no accessibility tree, but {' and '.join(agreement)} agree on "
            f"'{target.text}' at the same place"
        )
        return fused

    fused.verified = False
    fused.reason = (
        f"'{target.text or 'this region'}' was found by {target.source} only. "
        "Pixels alone do not verify a target: nothing structural confirms that "
        "there is a control there."
    )
    return fused
