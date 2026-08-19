"""Find a named thing on screen and return where to click it.

Ordering is the whole design: the accessibility tree is queried first because
it is *structural* — a button is a button because the application says so. OCR
is a fallback for apps that expose no tree (custom-drawn, some Electron), where
we are guessing from pixels and say so via `source="ocr"` and a lower
confidence.

A caller must never click a match it did not verify; see `visual safety` in the
mouse tool, which re-checks the foreground window before acting.
"""

from __future__ import annotations

import logging
import re
from typing import Iterable

from vision.ocr import get_ocr
from vision.schemas import ElementKind, UIElement, kind_for

log = logging.getLogger("nexus.vision.detector")

#: Below this a match is too weak to act on without asking.
MIN_MATCH_CONFIDENCE = 0.45


#: Words too common to carry any targeting signal on their own.
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "to", "in", "on", "at", "for", "and", "or",
        "is", "it", "this", "that", "with", "by", "from", "as", "be",
    }
)


def _content_tokens(text: str) -> set[str]:
    """Meaningful words only — stopwords and single letters carry no signal."""
    return {t for t in text.split() if len(t) > 1 and t not in _STOPWORDS}


def _normalise(text: str) -> str:
    """Lowercase, strip accelerators ('&Save') and collapse whitespace."""
    cleaned = (text or "").replace("&", "").strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def score(query: str, candidate: str) -> float:
    """How well `candidate` answers `query`, 0..1.

    Exact match beats prefix beats substring beats token overlap. Deliberately
    simple and explainable — a fuzzy library would produce confident matches
    for things the user did not mean.
    """
    q, c = _normalise(query), _normalise(candidate)
    if not q or not c:
        return 0.0
    if q == c:
        return 1.0
    if c.startswith(q):
        return 0.9
    if q in c:
        # Prefer short candidates: "Save" inside "Save" beats inside a paragraph.
        return max(0.6, 0.85 - (len(c) - len(q)) / 200.0)
    q_tokens = _content_tokens(q)
    c_tokens = _content_tokens(c)
    if not q_tokens:
        return 0.0
    if q_tokens <= c_tokens:
        return 0.7

    # Score on the *proportion* of the query that was found, not the raw count.
    # Counting raw overlap let a single shared stopword ("a") match an unrelated
    # control at 0.5 — a false positive that could send a click to the wrong
    # place, which is the one failure mode worth being strict about.
    overlap = len(q_tokens & c_tokens)
    if not overlap:
        return 0.0
    ratio = overlap / len(q_tokens)
    if ratio < 0.6:
        return 0.0
    return min(0.65, 0.3 + 0.35 * ratio)


def _from_uia(raw: dict) -> UIElement:
    return UIElement(
        text=str(raw.get("name", ""))[:120],
        kind=kind_for(str(raw.get("type", ""))),
        region=[int(v) for v in raw.get("rect", [0, 0, 0, 0])],
        center=[int(v) for v in raw.get("center", [0, 0])],
        control_type=str(raw.get("type", "")),
        automation_id=str(raw.get("automation_id", "")),
        enabled=bool(raw.get("enabled", True)),
        source="uia",
    )


class ElementDetector:
    async def elements(self, *, max_elements: int = 200) -> list[UIElement]:
        """Every addressable element in the foreground window."""
        # Imported here rather than at module scope: `automation` imports the
        # vision tools, which import this module, so a top-level import makes
        # the two packages uninitialisable in whichever order comes second.
        from automation.screen import observer

        tree = await observer.ui_tree(max_elements=max_elements)
        return [_from_uia(raw) for raw in tree]

    async def find(
        self,
        query: str,
        *,
        kind: ElementKind | None = None,
        allow_ocr: bool = True,
        min_confidence: float = MIN_MATCH_CONFIDENCE,
    ) -> UIElement | None:
        """Best match for `query`, or None. Structural first, pixels last."""
        best = self._best(await self.elements(), query, kind, min_confidence)
        if best is not None:
            return best

        if not allow_ocr:
            return None

        ocr = get_ocr()
        if not ocr.available:
            return None

        from automation.screen import observer

        shot = await observer.capture()
        result = await ocr.read(shot.path)
        if not result.words:
            return None

        # OCR gives words; a label like "Sign in" spans several, so try
        # adjacent runs as well as single words.
        candidates = list(result.words) + list(self._phrases(result.words))
        match = self._best(candidates, query, None, min_confidence)
        if match is not None:
            # Pixel matches are inherently less certain than structural ones.
            match.confidence = round(match.confidence * 0.8, 3)
            match.source = "ocr"
        return match

    @staticmethod
    def _phrases(words: list[UIElement], span: int = 3) -> Iterable[UIElement]:
        """Join runs of words that sit on the same line into phrase candidates."""
        for i in range(len(words)):
            for n in range(2, span + 1):
                chunk = words[i : i + n]
                if len(chunk) < n:
                    break
                tops = [w.region[1] for w in chunk]
                if max(tops) - min(tops) > 12:  # not the same line
                    break
                yield UIElement(
                    text=" ".join(w.text for w in chunk),
                    kind=ElementKind.TEXT,
                    region=[
                        min(w.region[0] for w in chunk),
                        min(w.region[1] for w in chunk),
                        max(w.region[2] for w in chunk),
                        max(w.region[3] for w in chunk),
                    ],
                    center=[
                        (min(w.region[0] for w in chunk) + max(w.region[2] for w in chunk)) // 2,
                        (min(w.region[1] for w in chunk) + max(w.region[3] for w in chunk)) // 2,
                    ],
                    source="ocr",
                )

    @staticmethod
    def _best(
        candidates: Iterable[UIElement],
        query: str,
        kind: ElementKind | None,
        min_confidence: float,
    ) -> UIElement | None:
        best: UIElement | None = None
        best_score = 0.0
        for element in candidates:
            if kind is not None and element.kind is not kind:
                continue
            value = score(query, element.text)
            if value > best_score:
                best, best_score = element, value
        if best is None or best_score < min_confidence:
            return None
        clone = best.model_copy()
        clone.confidence = round(best_score, 3)
        return clone

    # -- convenience shapes required by the spec -------------------------
    async def find_text(self, text: str) -> UIElement | None:
        return await self.find(text)

    async def find_button(self, label: str) -> UIElement | None:
        return await self.find(label, kind=ElementKind.BUTTON)

    async def find_input(self, label: str = "") -> UIElement | None:
        if label:
            return await self.find(label, kind=ElementKind.INPUT)
        inputs = [e for e in await self.elements() if e.kind is ElementKind.INPUT and e.enabled]
        return inputs[0] if inputs else None


detector = ElementDetector()
