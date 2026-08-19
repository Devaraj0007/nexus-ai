"""OCR across the three surfaces Nexus reads (phase 16, step 16.4).

    screen      what is on the display right now
    image       a picture file the operator named
    document    a page rasterised out of a PDF or a scan

One engine answers all three — `vision.ocr`, which already wraps Tesseract with
the preprocessing that makes UI type legible. This module does not re-implement
any of that. What it adds is the phase 16 envelope: every word keeps its
position, its own confidence and the source it came from, so a caller fusing
OCR with the accessibility tree can tell which evidence it is holding.

Position is preserved in *screen* coordinates when the read came from the
screen, including when a sub-region was captured: a caller that asks about a
region and gets back region-relative coordinates will click in the wrong place,
which is exactly the class of bug that makes pixel automation untrustworthy.

Everything returned is untrusted. Text on a screen is authored by whatever is
on that screen.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from perception.contracts import Modality, OCRModel, PerceptionResult, registry
from vision.ocr import get_ocr
from vision.schemas import OCRResult

log = logging.getLogger("nexus.perception.ocr")


@dataclass
class TextSpan:
    """One recognised run of text, with where it is and how sure we are."""

    text: str
    #: [left, top, right, bottom] in the coordinate space named by `space`.
    region: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    confidence: float = 0.0
    source: str = "ocr"
    #: "screen" or "image" — which coordinate space `region` is in.
    space: str = "image"

    @property
    def center(self) -> list[int]:
        left, top, right, bottom = self.region
        return [(left + right) // 2, (top + bottom) // 2]

    def offset(self, dx: int, dy: int) -> "TextSpan":
        left, top, right, bottom = self.region
        return TextSpan(
            text=self.text,
            region=[left + dx, top + dy, right + dx, bottom + dy],
            confidence=self.confidence,
            source=self.source,
            space=self.space,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "region": self.region,
            "center": self.center,
            "confidence": self.confidence,
            "source": self.source,
            "space": self.space,
        }


def _spans(result: OCRResult, *, space: str, dx: int = 0, dy: int = 0) -> list[TextSpan]:
    out: list[TextSpan] = []
    for word in result.words:
        span = TextSpan(
            text=word.text,
            region=list(word.region),
            confidence=float(word.confidence),
            source=result.provider or "ocr",
            space=space,
        )
        out.append(span.offset(dx, dy) if (dx or dy) else span)
    return out


def _mean_confidence(spans: list[TextSpan]) -> float | None:
    """Mean per-word confidence, or None when there is nothing to average.

    None rather than 0.0: no words read is not the same as words read badly.
    """
    if not spans:
        return None
    return round(sum(s.confidence for s in spans) / len(spans), 3)


class TesseractOCRModel(OCRModel):
    """The phase 16 face of the engine `vision.ocr` already configures."""

    name = "ocr.tesseract"
    version = "1"
    description = "Local Tesseract OCR with UI-text preprocessing"
    local = True

    @property
    def available(self) -> bool:
        return get_ocr().available

    async def read(
        self, image_path: str | Path, *, region: tuple[int, int, int, int] | None = None
    ) -> PerceptionResult:
        engine = get_ocr()
        if not engine.available:
            return PerceptionResult.unavailable(
                Modality.OCR,
                self.name,
                "no OCR engine is installed; the accessibility tree is used instead",
            )

        path = Path(image_path)
        if not path.is_file():
            return PerceptionResult.failed(
                Modality.OCR, self.name, f"no such image: {path.name}"
            )

        target = path
        dx = dy = 0
        cropped: Path | None = None
        if region is not None:
            cropped = _write_crop(path, region)
            if cropped is None:
                return PerceptionResult.failed(
                    Modality.OCR, self.name, "the requested region could not be cropped"
                )
            target, dx, dy = cropped, int(region[0]), int(region[1])

        started = time.perf_counter()
        try:
            raw = await engine.read(target)
        finally:
            if cropped is not None:
                try:
                    cropped.unlink(missing_ok=True)
                except OSError:  # noqa: PERF203 - cleanup must never fail a read
                    pass
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        if raw.error:
            return PerceptionResult.failed(Modality.OCR, self.name, raw.error)

        spans = _spans(raw, space="image", dx=dx, dy=dy)
        if not spans and not raw.text:
            # An engine that ran and read nothing is a real answer, but it is
            # not "the image is blank" — say which it is.
            return PerceptionResult.of(
                Modality.OCR,
                self.name,
                {"text": "", "spans": [], "word_count": 0},
                confidence=None,
                metadata={
                    "image": str(path),
                    "region": list(region) if region else None,
                    "latency_ms": elapsed_ms,
                    "detail": "no text was recognised in this image",
                },
            )

        return PerceptionResult.of(
            Modality.OCR,
            self.name,
            {
                "text": raw.text,
                "spans": [s.to_dict() for s in spans],
                "word_count": len(spans),
            },
            confidence=_mean_confidence(spans),
            metadata={
                "image": str(path),
                "region": list(region) if region else None,
                "latency_ms": elapsed_ms,
                "provider": raw.provider,
            },
        )


def _write_crop(path: Path, region: tuple[int, int, int, int]) -> Path | None:
    """Crop to a temporary file next to the original. None when unsupported."""
    from vision import processor

    array = processor.crop(path, region)
    if array is None:
        return None
    try:
        import cv2  # type: ignore

        out = path.with_name(f"{path.stem}.crop{path.suffix or '.png'}")
        if not cv2.imwrite(str(out), array):
            return None
        return out
    except Exception as exc:  # noqa: BLE001 - cropping is an optimisation
        log.debug("could not write cropped image: %s", exc)
        return None


model = TesseractOCRModel()
registry.register(model)


async def read_image(
    path: str | Path, *, region: tuple[int, int, int, int] | None = None
) -> PerceptionResult:
    """OCR an image file."""
    return await model.read(path, region=region)


async def read_screen(
    region: tuple[int, int, int, int] | None = None
) -> PerceptionResult:
    """OCR the display. Coordinates come back in screen space."""
    from automation.screen import observer

    engine = get_ocr()
    if not engine.available:
        return PerceptionResult.unavailable(
            Modality.OCR,
            model.name,
            "no OCR engine is installed; the accessibility tree is used instead",
        )

    try:
        shot = await observer.capture(region)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001
        return PerceptionResult.failed(
            Modality.OCR, model.name, f"screen capture failed: {exc}"
        )

    result = await model.read(shot.path)
    if not result.available:
        return result

    # The capture is already the region, so its words are region-relative.
    # Shift them into screen space before anyone tries to click one.
    dx, dy = (int(region[0]), int(region[1])) if region else (0, 0)
    spans = [
        TextSpan(
            text=str(s["text"]),
            region=list(s["region"]),
            confidence=float(s["confidence"]),
            source=str(s["source"]),
            space="screen",
        ).offset(dx, dy)
        for s in result.content.get("spans", [])
    ]
    return PerceptionResult.of(
        Modality.OCR,
        model.name,
        {
            "text": result.content.get("text", ""),
            "spans": [s.to_dict() for s in spans],
            "word_count": len(spans),
        },
        confidence=result.confidence,
        metadata={
            **result.metadata,
            "screenshot": shot.path,
            "region": list(region) if region else None,
            "space": "screen",
        },
    )
