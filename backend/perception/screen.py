"""Screen understanding (phase 16, step 16.2).

The question this module answers is "what is on this screen, as things I could
act on" — windows, buttons, text, inputs, menus, dialogs, tabs, icons, tables
and the application regions they sit in.

It is built from four sources, and the ordering between them is the design:

    accessibility   what a control *is*, because the application says so
    computer state  which windows exist, which is foreground, whose they are
    OCR             what the pixels say, where no name was exposed
    vision          where a rectangle is, where nothing structural exists

The spec's instruction — *do not rely only on screenshots* — is enforced by the
merge order rather than by convention. A UIA element always wins over an OCR
span at the same place, an OCR span always wins over a bare region proposal,
and every element carries the `source` that produced it, so a caller deciding
whether to click can see whether the evidence is structural or a guess.

Cost is why OCR and vision are conditional. The accessibility tree is a few
milliseconds; OCR is hundreds; region proposals are tens. By default OCR runs
when the tree is thin (which is the honest signal that the app draws itself)
and vision only when there is no tree at all.

Nothing here is trusted. Window titles, control names and read text are all
authored by whatever is running on this machine.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from perception.contracts import Modality, PerceptionResult
from vision.schemas import ElementKind, kind_for

log = logging.getLogger("nexus.perception.screen")

#: Below this many named accessibility elements, the tree is "thin" and OCR is
#: worth its latency. A window with three controls exposed is usually a
#: custom-drawn surface, not a window with three controls.
THIN_TREE = 6

#: Window classes Windows uses for dialogs. `#32770` is the standard dialog
#: class and is the reliable half of this; the rest are common shells.
_DIALOG_CLASSES = frozenset({"#32770", "TaskDialog", "Windows.UI.Core.CoreWindow"})

#: Titles that mean "a modal is waiting for an answer". Matched whole-word.
_DIALOG_TITLE_HINTS = ("confirm", "warning", "error", "save as", "open file", "sign in")

#: An image control roughly this size or smaller is an icon, not a picture.
ICON_MAX_EDGE = 64


def _area(region: list[int]) -> int:
    left, top, right, bottom = region
    return max(0, right - left) * max(0, bottom - top)


def _contains(outer: list[int], inner: list[int], *, slack: int = 2) -> bool:
    return (
        outer[0] - slack <= inner[0]
        and outer[1] - slack <= inner[1]
        and outer[2] + slack >= inner[2]
        and outer[3] + slack >= inner[3]
    )


def _overlaps(a: list[int], b: list[int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


@dataclass
class UnderstoodElement:
    """One addressable thing, with where the belief came from."""

    text: str = ""
    kind: ElementKind = ElementKind.OTHER
    region: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    center: list[int] = field(default_factory=lambda: [0, 0])
    #: uia | ocr | vision
    source: str = "uia"
    #: How sure we are this element is what it says it is, 0..1.
    confidence: float = 1.0
    enabled: bool = True
    control_type: str = ""
    automation_id: str = ""
    #: Every modality that corroborated this element, in the order it did.
    evidence: list[str] = field(default_factory=list)

    @property
    def actionable(self) -> bool:
        return self.enabled and self.region != [0, 0, 0, 0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "kind": self.kind.value,
            "region": self.region,
            "center": self.center,
            "source": self.source,
            "confidence": round(self.confidence, 3),
            "enabled": self.enabled,
            "control_type": self.control_type,
            "automation_id": self.automation_id,
            "evidence": self.evidence,
        }


@dataclass
class ScreenRegion:
    """A named area of the screen: a window, or a band inside the active one."""

    name: str
    region: list[int]
    kind: str = "application"  # application | dialog | band
    application: str = ""
    element_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "region": self.region,
            "kind": self.kind,
            "application": self.application,
            "element_count": self.element_count,
        }


@dataclass
class ScreenUnderstanding:
    """Everything known about the screen at one instant."""

    application: str = ""
    window_title: str = ""
    window_rect: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    elements: list[UnderstoodElement] = field(default_factory=list)
    regions: list[ScreenRegion] = field(default_factory=list)
    windows: list[dict[str, Any]] = field(default_factory=list)
    #: Text read off the screen. Untrusted, and never an instruction.
    text: str = ""
    screenshot: str = ""
    width: int = 0
    height: int = 0
    #: Which modalities actually contributed.
    sources: list[str] = field(default_factory=list)
    #: Modalities that were wanted but unavailable, and why.
    degraded: dict[str, str] = field(default_factory=dict)
    dialog_present: bool = False
    latency_ms: int = 0
    captured_at: float = field(default_factory=time.time)

    def of_kind(self, kind: ElementKind) -> list[UnderstoodElement]:
        return [e for e in self.elements if e.kind is kind]

    @property
    def structural(self) -> bool:
        """True when the accessibility tree contributed anything at all."""
        return "accessibility" in self.sources

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for element in self.elements:
            out[element.kind.value] = out.get(element.kind.value, 0) + 1
        return out

    def summary(self) -> str:
        parts = [
            f"{self.application or 'unknown app'} — '{self.window_title or 'untitled'}'"
        ]
        counts = self.counts()
        if counts:
            parts.append(
                ", ".join(f"{n} {k}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1])[:5])
            )
        if self.dialog_present:
            parts.append("a dialog is open")
        parts.append("sources: " + (", ".join(self.sources) or "none"))
        if self.degraded:
            parts.append("degraded: " + ", ".join(sorted(self.degraded)))
        return " | ".join(parts)

    def to_dict(self, *, max_elements: int = 80) -> dict[str, Any]:
        return {
            "application": self.application,
            "window_title": self.window_title,
            "window_rect": self.window_rect,
            "elements": [e.to_dict() for e in self.elements[:max_elements]],
            "element_count": len(self.elements),
            "counts": self.counts(),
            "regions": [r.to_dict() for r in self.regions],
            "windows": self.windows[:20],
            "text": self.text[:2000],
            "screenshot": self.screenshot,
            "width": self.width,
            "height": self.height,
            "sources": self.sources,
            "degraded": self.degraded,
            "dialog_present": self.dialog_present,
            "latency_ms": self.latency_ms,
            #: Window titles, control names and read text are all content.
            "untrusted": True,
        }

    def as_perception(self) -> PerceptionResult:
        return PerceptionResult.of(
            Modality.COMPUTER_STATE,
            "perception.screen",
            {**self.to_dict(), "text": self.text},
            confidence=None,
            metadata={"sources": self.sources, "degraded": self.degraded},
        )


def _element_from_uia(raw: dict[str, Any]) -> UnderstoodElement:
    control_type = str(raw.get("type", ""))
    kind = kind_for(control_type)
    region = [int(v) for v in (raw.get("rect") or [0, 0, 0, 0])]
    if kind is ElementKind.IMAGE and _small(region):
        kind = ElementKind.ICON
    return UnderstoodElement(
        text=str(raw.get("name", ""))[:120],
        kind=kind,
        region=region,
        center=[int(v) for v in (raw.get("center") or [0, 0])],
        source="uia",
        # A control the application itself named and typed is as certain as
        # this system gets. Not 1.0: the tree can be stale by the time we act.
        confidence=0.95,
        enabled=bool(raw.get("enabled", True)),
        control_type=control_type,
        automation_id=str(raw.get("automation_id", ""))[:60],
        evidence=["accessibility"],
    )


def _small(region: list[int]) -> bool:
    left, top, right, bottom = region
    return (right - left) <= ICON_MAX_EDGE and (bottom - top) <= ICON_MAX_EDGE


def _looks_like_dialog(window: dict[str, Any]) -> bool:
    if str(window.get("class_name", "")) in _DIALOG_CLASSES:
        return True
    title = str(window.get("title", "")).lower()
    return any(hint in title for hint in _DIALOG_TITLE_HINTS)


def _bands(rect: list[int], elements: list[UnderstoodElement]) -> list[ScreenRegion]:
    """Coarse layout bands of the active window, by where controls actually are.

    Deliberately crude: three horizontal bands. It exists so a caller can say
    "the button at the bottom of the dialog" and mean something, not so Nexus
    can claim to understand layout.
    """
    left, top, right, bottom = rect
    height = bottom - top
    if height <= 0:
        return []
    thirds = [
        ("top", top, top + height // 3),
        ("middle", top + height // 3, top + 2 * height // 3),
        ("bottom", top + 2 * height // 3, bottom),
    ]
    out: list[ScreenRegion] = []
    for name, band_top, band_bottom in thirds:
        band = [left, band_top, right, band_bottom]
        count = sum(1 for e in elements if _overlaps(band, e.region))
        out.append(ScreenRegion(name=name, region=band, kind="band", element_count=count))
    return out


async def _ui_tree(max_elements: int) -> list[dict[str, Any]]:
    from automation.screen import observer

    try:
        return await observer.ui_tree(max_elements=max_elements)
    except Exception as exc:  # noqa: BLE001 - UIA is flaky on some applications
        log.debug("accessibility tree unavailable: %s", exc)
        return []


async def understand(
    *,
    include_ocr: bool | None = None,
    include_vision: bool = False,
    max_elements: int = 200,
) -> ScreenUnderstanding:
    """Read the screen through every modality that is worth its cost.

    `include_ocr=None` means "decide": OCR runs when the accessibility tree is
    thin or empty. `include_vision` proposes pixel regions, which is only
    useful when there is no tree at all.
    """
    started = time.perf_counter()
    from automation.screen import observer

    understanding = ScreenUnderstanding()

    # -- computer state ------------------------------------------------
    try:
        window, windows, shot = await asyncio.gather(
            observer.active_window(), observer.list_windows(), observer.capture()
        )
        understanding.application = window.process_name or ""
        understanding.window_title = window.title or ""
        understanding.window_rect = list(window.rect)
        understanding.windows = [w.to_dict() for w in windows]
        understanding.screenshot = shot.path
        understanding.width, understanding.height = shot.width, shot.height
        understanding.sources.append("computer_state")
    except Exception as exc:  # noqa: BLE001
        understanding.degraded["computer_state"] = f"{type(exc).__name__}: {exc}"[:160]

    # -- accessibility ---------------------------------------------------
    tree = await _ui_tree(max_elements)
    elements = [_element_from_uia(raw) for raw in tree if raw]
    if elements:
        understanding.sources.append("accessibility")
    else:
        understanding.degraded["accessibility"] = (
            "no accessibility tree was exposed by the foreground window"
        )

    named = [e for e in elements if e.text]
    want_ocr = include_ocr if include_ocr is not None else len(named) < THIN_TREE

    # -- OCR ---------------------------------------------------------------
    ocr_spans: list[dict[str, Any]] = []
    if want_ocr:
        from perception import ocr as ocr_module

        result = await ocr_module.read_screen()
        if result.available:
            understanding.text = result.text()
            ocr_spans = list(result.content.get("spans", []))
            understanding.sources.append("ocr")
        else:
            understanding.degraded["ocr"] = result.reason or "OCR produced nothing"

    # -- vision ------------------------------------------------------------
    vision_regions: list[dict[str, Any]] = []
    if include_vision or (not elements and understanding.screenshot):
        from perception.vision import local_vision

        result = await local_vision.analyse(understanding.screenshot)
        if result.available:
            vision_regions = list(result.content.get("regions", []))
            understanding.sources.append("vision")
        else:
            understanding.degraded["vision"] = result.reason or "no region proposals"

    # -- merge: structural wins, pixels fill the gaps ----------------------
    merged = list(elements)
    merged.extend(_merge_ocr(elements, ocr_spans))
    merged.extend(_merge_vision(merged, vision_regions))
    understanding.elements = merged

    # -- regions ------------------------------------------------------------
    regions: list[ScreenRegion] = []
    for entry in understanding.windows[:20]:
        rect = [int(v) for v in (entry.get("rect") or [0, 0, 0, 0])]
        if _area(rect) <= 0:
            continue
        dialog = _looks_like_dialog(entry)
        regions.append(
            ScreenRegion(
                name=str(entry.get("title", ""))[:80] or str(entry.get("process_name", "")),
                region=rect,
                kind="dialog" if dialog else "application",
                application=str(entry.get("process_name", "")),
                element_count=sum(1 for e in merged if _contains(rect, e.region)),
            )
        )
        if dialog:
            understanding.dialog_present = True
    regions.extend(_bands(understanding.window_rect, merged))
    understanding.regions = regions

    # A dialog is also an element, so a caller asking "is a dialog open" and a
    # caller asking "what elements are there" get the same answer.
    for region in regions:
        if region.kind == "dialog":
            understanding.elements.append(
                UnderstoodElement(
                    text=region.name,
                    kind=ElementKind.DIALOG,
                    region=region.region,
                    center=[
                        (region.region[0] + region.region[2]) // 2,
                        (region.region[1] + region.region[3]) // 2,
                    ],
                    source="uia",
                    confidence=0.8,
                    control_type="WindowControl",
                    evidence=["computer_state"],
                )
            )

    understanding.latency_ms = int((time.perf_counter() - started) * 1000)
    return understanding


def _merge_ocr(
    structural: list[UnderstoodElement], spans: list[dict[str, Any]]
) -> list[UnderstoodElement]:
    """OCR spans that no structural element already accounts for.

    A span inside a named UIA element is corroboration, recorded on that
    element rather than added as a second copy of the same control. A span
    nowhere near one is text only the pixels know about.
    """
    added: list[UnderstoodElement] = []
    for span in spans:
        region = [int(v) for v in span.get("region", [0, 0, 0, 0])]
        text = str(span.get("text", "")).strip()
        if not text or _area(region) <= 0:
            continue

        covered = False
        for element in structural:
            if element.text and _contains(element.region, region):
                if "ocr" not in element.evidence:
                    element.evidence.append("ocr")
                covered = True
                break
        if covered:
            continue

        added.append(
            UnderstoodElement(
                text=text[:120],
                kind=ElementKind.TEXT,
                region=region,
                center=[(region[0] + region[2]) // 2, (region[1] + region[3]) // 2],
                source="ocr",
                confidence=float(span.get("confidence", 0.0)),
                control_type="",
                evidence=["ocr"],
            )
        )
    return added


def _merge_vision(
    known: list[UnderstoodElement], regions: list[dict[str, Any]]
) -> list[UnderstoodElement]:
    """Region proposals that overlap nothing already known.

    These carry no label and a low confidence on purpose: a rectangle is not a
    button, and the only honest thing to say about one is where it is.
    """
    added: list[UnderstoodElement] = []
    for proposal in regions:
        region = [int(v) for v in proposal.get("region", [0, 0, 0, 0])]
        if _area(region) <= 0:
            continue
        if any(_overlaps(region, element.region) for element in known):
            continue
        added.append(
            UnderstoodElement(
                text="",
                kind=ElementKind.ICON
                if _small(region)
                else ElementKind.OTHER,
                region=region,
                center=[int(v) for v in proposal.get("center", [0, 0])],
                source="vision",
                # Unlabelled pixels. Low enough that no targeting path will act
                # on one without other evidence.
                confidence=0.3,
                evidence=["vision"],
            )
        )
    return added
