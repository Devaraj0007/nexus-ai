"""Turn a screenshot plus the accessibility tree into a ScreenState.

This is the single place that answers "what is on screen right now" in a shape
the agent can plan against. It reuses `automation.screen.observer` for capture
and the UIA tree, and only reaches for OCR when the tree is empty — which is
the honest signal that the application draws its own UI.
"""

from __future__ import annotations

import logging

from automation.screen import observer
from vision.element_detector import _from_uia
from vision.ocr import get_ocr
from vision.schemas import ScreenState

log = logging.getLogger("nexus.vision.analyzer")


class ScreenAnalyzer:
    async def analyse(
        self,
        *,
        include_ocr: bool = False,
        max_elements: int = 120,
    ) -> ScreenState:
        """Capture and interpret the current screen.

        `include_ocr=True` forces text recognition; otherwise OCR runs only as
        a fallback when the accessibility tree yields nothing.
        """
        window = await observer.active_window()
        shot = await observer.capture()
        tree = await observer.ui_tree(max_elements=max_elements)
        elements = [_from_uia(raw) for raw in tree]

        state = ScreenState(
            application=window.process_name or "",
            window_title=window.title or "",
            elements=elements,
            screenshot=shot.path,
            width=shot.width,
            height=shot.height,
            degraded=not elements,
        )

        want_ocr = include_ocr or not elements
        if want_ocr:
            ocr = get_ocr()
            if ocr.available:
                result = await ocr.read(shot.path)
                state.text = result.text
                state.ocr_used = True
                if not elements and result.words:
                    # No tree at all: the words are the only handles we have.
                    state.elements = result.words[:max_elements]
            elif not elements:
                log.debug("no UIA tree and no OCR engine; screen state is minimal")

        return state


analyzer = ScreenAnalyzer()
