"""Image preprocessing for OCR.

Screenshots are the worst case for OCR: small anti-aliased UI type, often light
text on dark chrome. Upscaling and binarising before recognition matters far
more than the choice of engine.

Every function degrades to a no-op if OpenCV/Pillow are missing, so a machine
without them loses accuracy rather than the feature.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("nexus.vision.processor")

try:
    # numpy is imported deliberately and not used directly: OpenCV returns
    # ndarrays, so a working cv2 without a working numpy would fail later, at
    # the first image operation, instead of here at the capability check.
    import cv2  # type: ignore
    import numpy  # type: ignore  # noqa: F401

    _CV_OK = True
except Exception:  # noqa: BLE001
    _CV_OK = False

try:
    from PIL import Image  # type: ignore

    _PIL_OK = True
except Exception:  # noqa: BLE001
    _PIL_OK = False


def available() -> bool:
    return _CV_OK or _PIL_OK


def load(path: str | Path) -> Any | None:
    """Read an image as a BGR array, or None if it cannot be read."""
    if not _CV_OK:
        return None
    try:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return image if image is not None and image.size else None
    except Exception as exc:  # noqa: BLE001
        log.debug("could not read %s: %s", path, exc)
        return None


def prepare_for_ocr(path: str | Path, *, scale: float = 2.0) -> Any | None:
    """Upscale, grey, denoise and binarise so UI text is legible to OCR.

    Returns an array suitable for handing to an OCR engine, or None when image
    support is unavailable — callers then pass the original file through.
    """
    image = load(path)
    if image is None:
        return None
    try:
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if scale and scale != 1.0:
            grey = cv2.resize(
                grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )

        # Light-on-dark is common in dark-themed apps; OCR engines expect the
        # opposite, so invert when the image is predominantly dark.
        if float(grey.mean()) < 110.0:
            grey = cv2.bitwise_not(grey)

        grey = cv2.bilateralFilter(grey, 5, 40, 40)
        binary = cv2.adaptiveThreshold(
            grey, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )
        return binary
    except Exception as exc:  # noqa: BLE001 - never fail a task over preprocessing
        log.debug("preprocessing failed for %s: %s", path, exc)
        return None


def crop(path: str | Path, region: tuple[int, int, int, int]) -> Any | None:
    """Crop [left, top, right, bottom], clamped to the image."""
    image = load(path)
    if image is None:
        return None
    height, width = image.shape[:2]
    left, top, right, bottom = region
    left, top = max(0, int(left)), max(0, int(top))
    right, bottom = min(width, int(right)), min(height, int(bottom))
    if right <= left or bottom <= top:
        return None
    return image[top:bottom, left:right]


def dimensions(path: str | Path) -> tuple[int, int]:
    """(width, height) of an image, or (0, 0)."""
    image = load(path)
    if image is not None:
        h, w = image.shape[:2]
        return int(w), int(h)
    if _PIL_OK:
        try:
            with Image.open(str(path)) as im:
                return int(im.width), int(im.height)
        except Exception:  # noqa: BLE001
            pass
    return 0, 0
