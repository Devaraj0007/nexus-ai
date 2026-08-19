"""Mouse control.

Every pointer action is anchored to an *expected window*. If the foreground
window is not what the plan expected, the action is refused rather than
clicked into whatever happens to be in front (spec section 28).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from automation.registry import ExecutionScope, ToolResult, registry, timed
from automation.screen import observer
from security.risk_classifier import RiskLevel

log = logging.getLogger("nexus.mouse")

try:
    import pyautogui  # type: ignore

    pyautogui.FAILSAFE = True  # slam the pointer into a corner to abort
    pyautogui.PAUSE = 0.05
    _PYAUTOGUI_OK = True
except Exception as _exc:  # noqa: BLE001
    log.warning("pyautogui unavailable: %s", _exc)
    _PYAUTOGUI_OK = False


def screen_size() -> tuple[int, int]:
    if not _PYAUTOGUI_OK:
        return (0, 0)
    size = pyautogui.size()
    return int(size.width), int(size.height)


async def guard_focus(expected_window: str) -> tuple[bool, str]:
    """Confirm the foreground window still matches what the plan expected."""
    if not expected_window:
        return True, ""
    active = await observer.active_window()
    haystack = f"{active.title} {active.process_name}".lower()
    if expected_window.lower() in haystack:
        return True, ""
    return False, (
        f"foreground window is '{active.title or active.process_name or 'unknown'}', "
        f"but '{expected_window}' was expected — refusing to act"
    )


def _validate_point(x: int, y: int) -> tuple[int, int]:
    width, height = screen_size()
    if width and height and not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"({x}, {y}) is outside the {width}x{height} screen")
    return int(x), int(y)


class ClickParams(BaseModel):
    x: int | None = Field(default=None, description="Absolute X; omit to click where the pointer is")
    y: int | None = Field(default=None)
    button: Literal["left", "right", "middle"] = "left"
    clicks: int = Field(default=1, ge=1, le=3)
    #: Preferred over raw coordinates: resolve the target from the UI tree.
    element_name: str = Field(default="", description="Accessible name of the control to click")
    expected_window: str = Field(default="", description="Window that must be in front")


@registry.register(
    "mouse_click",
    description="Click a UI element by name, or at coordinates as a fallback",
    params_model=ClickParams,
    permission_level=RiskLevel.MODERATE,
    category="input",
    requires_focus=True,
    example='mouse_click({"element_name": "Save", "expected_window": "Notepad"})',
)
async def _mouse_click(params: ClickParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PYAUTOGUI_OK:
            return ToolResult.fail("pyautogui is not available on this machine")

        ok, why = await guard_focus(params.expected_window)
        if not ok:
            return ToolResult.fail(why)

        target: tuple[int, int] | None = None
        resolved_via = "pointer"

        if params.element_name:
            element = await observer.find_element(params.element_name, timeout=3.0)
            if element is None:
                return ToolResult.fail(
                    f"No control named '{params.element_name}' is visible; "
                    "not falling back to guessed coordinates"
                )
            target = (element["center"][0], element["center"][1])
            resolved_via = "ui_automation"
        elif params.x is not None and params.y is not None:
            try:
                target = _validate_point(params.x, params.y)
            except ValueError as exc:
                return ToolResult.fail(str(exc))
            resolved_via = "coordinates"

        def _do() -> None:
            if target is not None:
                pyautogui.click(target[0], target[1], clicks=params.clicks, button=params.button)
            else:
                pyautogui.click(clicks=params.clicks, button=params.button)

        await asyncio.to_thread(_do)
        await asyncio.sleep(0.25)
        shot = await observer.capture()

        return ToolResult(
            success=True,
            message=f"{params.button} click ×{params.clicks} via {resolved_via}"
            + (f" at {target}" if target else ""),
            data={"position": list(target) if target else None, "resolved_via": resolved_via},
            evidence=shot.path,
        )

    return await timed(run)


class MoveParams(BaseModel):
    x: int
    y: int
    duration: float = Field(default=0.2, ge=0.0, le=3.0)


@registry.register(
    "mouse_move",
    description="Move the pointer to absolute coordinates",
    params_model=MoveParams,
    permission_level=RiskLevel.SAFE,
    category="input",
    example='mouse_move({"x": 400, "y": 300})',
    # Absolute coordinates on *this* screen (phase 14, step 12).
    scope=ExecutionScope.LOCAL,
)
async def _mouse_move(params: MoveParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PYAUTOGUI_OK:
            return ToolResult.fail("pyautogui is not available")
        try:
            x, y = _validate_point(params.x, params.y)
        except ValueError as exc:
            return ToolResult.fail(str(exc))
        await asyncio.to_thread(pyautogui.moveTo, x, y, params.duration)
        return ToolResult.ok(f"Pointer moved to ({x}, {y})", position=[x, y])

    return await timed(run)


class DragParams(BaseModel):
    from_x: int
    from_y: int
    to_x: int
    to_y: int
    duration: float = Field(default=0.5, ge=0.0, le=5.0)
    expected_window: str = Field(default="")


@registry.register(
    "mouse_drag",
    description="Drag from one point to another",
    params_model=DragParams,
    permission_level=RiskLevel.MODERATE,
    category="input",
    requires_focus=True,
    example='mouse_drag({"from_x": 100, "from_y": 100, "to_x": 400, "to_y": 400})',
    scope=ExecutionScope.LOCAL,
)
async def _mouse_drag(params: DragParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PYAUTOGUI_OK:
            return ToolResult.fail("pyautogui is not available")
        ok, why = await guard_focus(params.expected_window)
        if not ok:
            return ToolResult.fail(why)
        try:
            start = _validate_point(params.from_x, params.from_y)
            end = _validate_point(params.to_x, params.to_y)
        except ValueError as exc:
            return ToolResult.fail(str(exc))

        def _do() -> None:
            pyautogui.moveTo(start[0], start[1])
            pyautogui.dragTo(end[0], end[1], duration=params.duration, button="left")

        await asyncio.to_thread(_do)
        shot = await observer.capture()
        return ToolResult(
            success=True,
            message=f"Dragged {start} → {end}",
            data={"from": list(start), "to": list(end)},
            evidence=shot.path,
        )

    return await timed(run)


class ScrollParams(BaseModel):
    amount: int = Field(description="Positive scrolls up, negative scrolls down")
    expected_window: str = Field(default="")

    @field_validator("amount")
    @classmethod
    def _bounded(cls, v: int) -> int:
        if abs(v) > 30:
            raise ValueError("scroll amount must be between -30 and 30 notches")
        return v


@registry.register(
    "mouse_scroll",
    description="Scroll the active window",
    params_model=ScrollParams,
    permission_level=RiskLevel.SAFE,
    category="input",
    example='mouse_scroll({"amount": -5})',
    scope=ExecutionScope.LOCAL,
)
async def _mouse_scroll(params: ScrollParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PYAUTOGUI_OK:
            return ToolResult.fail("pyautogui is not available")
        ok, why = await guard_focus(params.expected_window)
        if not ok:
            return ToolResult.fail(why)
        await asyncio.to_thread(pyautogui.scroll, params.amount * 120)
        return ToolResult.ok(f"Scrolled {params.amount} notches", amount=params.amount)

    return await timed(run)


class PointerStateParams(BaseModel):
    pass


@registry.register(
    "get_pointer_state",
    description="Report the pointer position and screen dimensions",
    params_model=PointerStateParams,
    permission_level=RiskLevel.SAFE,
    category="input",
    example="get_pointer_state({})",
    # Reads where another person's cursor is. Not ours to ask for.
    scope=ExecutionScope.LOCAL,
)
async def _pointer_state(params: PointerStateParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PYAUTOGUI_OK:
            return ToolResult.fail("pyautogui is not available")
        pos = await asyncio.to_thread(pyautogui.position)
        width, height = screen_size()
        return ToolResult.ok(
            f"Pointer at ({pos.x}, {pos.y}) on a {width}x{height} screen",
            x=int(pos.x),
            y=int(pos.y),
            screen_width=width,
            screen_height=height,
        )

    return await timed(run)
