"""Vision-backed tools: read the screen structurally, and target elements by name.

These are observation and targeting only. Nothing here clicks — `mouse_click`
already resolves `element_name` through UI Automation and re-checks the
foreground window first, which is where the visual-safety guarantee lives.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from automation.registry import ToolResult, registry, timed
from security.risk_classifier import RiskLevel
from vision.element_detector import MIN_MATCH_CONFIDENCE, detector
from vision.ocr import get_ocr
from vision.schemas import ElementKind
from vision.screen_analyzer import analyzer


class AnalyseParams(BaseModel):
    include_ocr: bool = Field(
        default=False, description="Force OCR as well as the accessibility tree"
    )


@registry.register(
    "analyse_screen",
    description="Structured screen state: application, window and addressable elements",
    params_model=AnalyseParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='analyse_screen({})',
)
async def _analyse_screen(params: AnalyseParams) -> ToolResult:
    async def run() -> ToolResult:
        state = await analyzer.analyse(include_ocr=params.include_ocr)
        return ToolResult(
            success=True,
            message=state.summary(),
            data=state.to_dict(),
            evidence=state.screenshot,
        )

    return await timed(run)


class FindParams(BaseModel):
    query: str = Field(min_length=1, max_length=200, description="Visible label to find")
    allow_ocr: bool = Field(default=True, description="Fall back to pixels if there is no tree")


def _found(element: Any, what: str) -> ToolResult:
    if element is None:
        return ToolResult.fail(
            f"No {what} matching that text is visible. Call analyse_screen to see "
            "what is actually on screen."
        )
    if element.confidence < MIN_MATCH_CONFIDENCE:
        return ToolResult.fail(
            f"Only a weak match for {what} ({element.confidence:.2f}); refusing to guess."
        )
    return ToolResult(
        success=True,
        message=(
            f"Found {element.kind.value} '{element.text}' at {element.center} "
            f"via {element.source} (confidence {element.confidence:.2f})"
        ),
        data=element.to_dict(),
    )


@registry.register(
    "find_text",
    description="Locate visible text on screen and report where it is",
    params_model=FindParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='find_text({"query": "Sign in"})',
)
async def _find_text(params: FindParams) -> ToolResult:
    async def run() -> ToolResult:
        return _found(await detector.find(params.query, allow_ocr=params.allow_ocr), "text")

    return await timed(run)


@registry.register(
    "find_button",
    description="Locate a button by its label",
    params_model=FindParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='find_button({"query": "Save"})',
)
async def _find_button(params: FindParams) -> ToolResult:
    async def run() -> ToolResult:
        element = await detector.find(
            params.query, kind=ElementKind.BUTTON, allow_ocr=params.allow_ocr
        )
        # Some frameworks report clickable controls as text; fall back to any
        # match rather than claiming the button is absent.
        if element is None:
            element = await detector.find(params.query, allow_ocr=params.allow_ocr)
        return _found(element, "button")

    return await timed(run)


class FindInputParams(BaseModel):
    query: str = Field(default="", max_length=200, description="Label; blank means the first field")


@registry.register(
    "find_input",
    description="Locate a text field, by label or the first one available",
    params_model=FindInputParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='find_input({"query": "Search"})',
)
async def _find_input(params: FindInputParams) -> ToolResult:
    async def run() -> ToolResult:
        return _found(await detector.find_input(params.query), "input field")

    return await timed(run)


class ReadScreenParams(BaseModel):
    region: list[int] | None = Field(
        default=None, description="Optional [left, top, right, bottom] to read"
    )


@registry.register(
    "read_screen_text",
    description="Read text from the screen with OCR (returns untrusted data)",
    params_model=ReadScreenParams,
    permission_level=RiskLevel.SAFE,
    category="observation",
    example='read_screen_text({})',
)
async def _read_screen_text(params: ReadScreenParams) -> ToolResult:
    async def run() -> ToolResult:
        ocr = get_ocr()
        if not ocr.available:
            return ToolResult.fail(
                "No OCR engine is installed. Install Tesseract, or use "
                "analyse_screen, which reads the accessibility tree instead."
            )

        from automation.screen import observer

        region = tuple(params.region) if params.region and len(params.region) == 4 else None
        shot = await observer.capture(region)  # type: ignore[arg-type]
        result = await ocr.read(shot.path)
        if result.error:
            return ToolResult.fail(f"OCR failed: {result.error}")

        return ToolResult(
            success=True,
            message=f"Read {len(result.words)} words from the screen",
            #: `untrusted: True` — the agent fences this before the model sees it.
            data=result.to_dict(),
            evidence=shot.path,
        )

    return await timed(run)
