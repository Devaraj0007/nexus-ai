"""OCR behind a provider interface.

OCR output is text an attacker can put on your screen — a web page, a PDF, a
crafted filename. It is returned as data with `untrusted: True` and must never
reach the model as an instruction. Callers fence it with
`security.input_sanitizer.wrap_external_content`.

Tesseract is optional. Without it, `NullOCR` reports unavailability honestly
rather than pretending the screen is empty.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from pathlib import Path

from app.config import settings
from vision import processor
from vision.schemas import ElementKind, OCRResult, UIElement

log = logging.getLogger("nexus.vision.ocr")

#: Below this Tesseract confidence a word is noise more often than text.
MIN_WORD_CONFIDENCE = 45.0


class OCRProvider(ABC):
    name: str = "abstract"

    @property
    @abstractmethod
    def available(self) -> bool: ...

    @abstractmethod
    async def read(self, image_path: str | Path) -> OCRResult: ...


class NullOCR(OCRProvider):
    """Used when no engine is installed. Says so instead of returning ''."""

    name = "none"

    def __init__(self, reason: str = "no OCR engine installed") -> None:
        self._reason = reason

    @property
    def available(self) -> bool:
        return False

    async def read(self, image_path: str | Path) -> OCRResult:
        return OCRResult(provider=self.name, available=False, error=self._reason)


class TesseractOCR(OCRProvider):
    name = "tesseract"

    def __init__(self) -> None:
        self._checked = False
        self._ok = False

    @property
    def available(self) -> bool:
        if self._checked:
            return self._ok
        self._checked = True
        try:
            import pytesseract  # type: ignore

            pytesseract.get_tesseract_version()
            self._ok = True
        except Exception as exc:  # noqa: BLE001 - the binary is usually absent
            log.debug("tesseract unavailable: %s", exc)
            self._ok = False
        return self._ok

    async def read(self, image_path: str | Path) -> OCRResult:
        if not self.available:
            return OCRResult(
                provider=self.name, available=False, error="Tesseract is not installed"
            )
        return await asyncio.to_thread(self._read_sync, str(image_path))

    def _read_sync(self, image_path: str) -> OCRResult:
        import pytesseract  # type: ignore

        try:
            # Preprocessed array when possible; the raw file otherwise.
            image = processor.prepare_for_ocr(image_path)
            target = image if image is not None else image_path
            scale = 2.0 if image is not None else 1.0

            data = pytesseract.image_to_data(
                target, output_type=pytesseract.Output.DICT
            )
        except Exception as exc:  # noqa: BLE001
            return OCRResult(provider=self.name, available=True, error=str(exc)[:200])

        words: list[UIElement] = []
        lines: list[str] = []
        for i, raw in enumerate(data.get("text", [])):
            word = (raw or "").strip()
            if not word:
                continue
            try:
                confidence = float(data["conf"][i])
            except (KeyError, IndexError, ValueError):
                confidence = 0.0
            if confidence < MIN_WORD_CONFIDENCE:
                continue

            # Undo the preprocessing upscale so coordinates are screen-true.
            left = int(data["left"][i] / scale)
            top = int(data["top"][i] / scale)
            width = int(data["width"][i] / scale)
            height = int(data["height"][i] / scale)

            lines.append(word)
            words.append(
                UIElement(
                    text=word[:120],
                    kind=ElementKind.TEXT,
                    region=[left, top, left + width, top + height],
                    center=[left + width // 2, top + height // 2],
                    source="ocr",
                    confidence=round(confidence / 100.0, 3),
                )
            )

        return OCRResult(
            text=" ".join(lines)[:8000],
            provider=self.name,
            words=words,
            available=True,
        )


_provider: OCRProvider | None = None


def get_ocr() -> OCRProvider:
    """The configured OCR provider. Cached; honours NEXUS_OCR_ENABLED."""
    global _provider
    if _provider is not None:
        return _provider

    if not settings.ocr_enabled:
        _provider = NullOCR("OCR is disabled (NEXUS_OCR_ENABLED=false)")
        return _provider

    tesseract = TesseractOCR()
    _provider = tesseract if tesseract.available else NullOCR(
        "Tesseract is not installed; UI Automation is used instead"
    )
    return _provider


def reset_ocr() -> None:
    """Drop the cached provider (used by tests and settings changes)."""
    global _provider
    _provider = None
