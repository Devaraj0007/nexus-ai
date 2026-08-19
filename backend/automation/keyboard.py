"""Keyboard control.

Only an allow-listed set of keys and hotkeys can be pressed. Combinations that
reach OS-level surfaces Nexus must not drive (Ctrl+Alt+Del, Win+R, Win+L) are
rejected outright — those are the operator's, not the agent's.
"""

from __future__ import annotations

import asyncio
import logging

from pydantic import BaseModel, Field, field_validator

from automation.mouse import guard_focus
from automation.registry import ExecutionScope, ToolResult, registry, timed
from automation.screen import observer
from security.risk_classifier import RiskLevel

log = logging.getLogger("nexus.keyboard")

try:
    import pyautogui  # type: ignore

    _PYAUTOGUI_OK = True
except Exception:  # noqa: BLE001
    _PYAUTOGUI_OK = False

ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "enter", "return", "tab", "escape", "esc", "space", "backspace", "delete",
        "up", "down", "left", "right", "home", "end", "pageup", "pagedown",
        "insert", "printscreen",
        *(f"f{i}" for i in range(1, 13)),
        *"abcdefghijklmnopqrstuvwxyz",
        *"0123456789",
        "shift", "ctrl", "alt", "win",
        "-", "=", "[", "]", "\\", ";", "'", ",", ".", "/", "`",
    }
)

#: Modifier combinations Nexus refuses to send.
FORBIDDEN_HOTKEYS: tuple[frozenset[str], ...] = (
    frozenset({"ctrl", "alt", "delete"}),
    frozenset({"win", "r"}),      # Run dialog = arbitrary command execution
    frozenset({"win", "l"}),      # lock the workstation
    frozenset({"win", "x"}),      # power user menu -> admin surfaces
    frozenset({"ctrl", "shift", "escape"}),  # task manager
    frozenset({"alt", "f4"}),     # close without asking; use close_application
)

_COMMON_HOTKEYS = {
    "copy": ("ctrl", "c"),
    "paste": ("ctrl", "v"),
    "cut": ("ctrl", "x"),
    "save": ("ctrl", "s"),
    "select_all": ("ctrl", "a"),
    "undo": ("ctrl", "z"),
    "redo": ("ctrl", "y"),
    "find": ("ctrl", "f"),
    "new_tab": ("ctrl", "t"),
    "close_tab": ("ctrl", "w"),
    "refresh": ("f5",),
}


def _normalise(key: str) -> str:
    key = key.strip().lower()
    return {"esc": "escape", "return": "enter", "windows": "win", "cmd": "win"}.get(key, key)


class TypeParams(BaseModel):
    text: str = Field(max_length=5000, description="Literal text to type")
    interval: float = Field(default=0.01, ge=0.0, le=0.5)
    expected_window: str = Field(default="", description="Window that must be in front")
    press_enter: bool = Field(default=False)


@registry.register(
    "type_text",
    description="Type literal text into the focused control",
    params_model=TypeParams,
    permission_level=RiskLevel.MODERATE,
    category="input",
    requires_focus=True,
    example='type_text({"text": "hello", "expected_window": "Notepad"})',
)
async def _type_text(params: TypeParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PYAUTOGUI_OK:
            return ToolResult.fail("pyautogui is not available")

        ok, why = await guard_focus(params.expected_window)
        if not ok:
            return ToolResult.fail(why)

        def _do() -> None:
            pyautogui.typewrite(params.text, interval=params.interval)
            if params.press_enter:
                pyautogui.press("enter")

        await asyncio.to_thread(_do)
        await asyncio.sleep(0.2)
        shot = await observer.capture()
        return ToolResult(
            success=True,
            message=f"Typed {len(params.text)} characters"
            + (" and pressed Enter" if params.press_enter else ""),
            data={"length": len(params.text), "pressed_enter": params.press_enter},
            evidence=shot.path,
        )

    return await timed(run)


class KeyParams(BaseModel):
    key: str = Field(description="A single key, e.g. enter, tab, escape, f5")
    presses: int = Field(default=1, ge=1, le=10)
    expected_window: str = Field(default="")

    @field_validator("key")
    @classmethod
    def _allowed(cls, v: str) -> str:
        key = _normalise(v)
        if key not in ALLOWED_KEYS:
            raise ValueError(f"'{v}' is not an allowed key")
        return key


@registry.register(
    "press_key",
    description="Press a single key such as enter, tab, escape or a function key",
    params_model=KeyParams,
    permission_level=RiskLevel.MODERATE,
    category="input",
    requires_focus=True,
    example='press_key({"key": "enter"})',
)
async def _press_key(params: KeyParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PYAUTOGUI_OK:
            return ToolResult.fail("pyautogui is not available")
        ok, why = await guard_focus(params.expected_window)
        if not ok:
            return ToolResult.fail(why)

        await asyncio.to_thread(pyautogui.press, params.key, params.presses)
        await asyncio.sleep(0.15)
        return ToolResult.ok(
            f"Pressed {params.key} ×{params.presses}", key=params.key, presses=params.presses
        )

    return await timed(run)


#: Keys currently held down by `key_down`, so they can always be released again.
#: A modifier left stuck down would silently corrupt every later keystroke, so
#: the emergency stop releases everything in here.
_HELD: set[str] = set()

#: Holding these open OS-level surfaces or traps the desktop; press them as a
#: complete hotkey instead, where the forbidden-combination check applies.
_UNHOLDABLE = frozenset({"win"})


def held_keys() -> set[str]:
    return set(_HELD)


async def release_all_keys() -> list[str]:
    """Release every key `key_down` is holding. Safe to call when none are."""
    if not _HELD or not _PYAUTOGUI_OK:
        released = sorted(_HELD)
        _HELD.clear()
        return released
    released = sorted(_HELD)
    for key in released:
        try:
            await asyncio.to_thread(pyautogui.keyUp, key)
        except Exception as exc:  # noqa: BLE001 - keep releasing the rest
            log.warning("could not release %s: %s", key, exc)
    _HELD.clear()
    return released


class HoldParams(BaseModel):
    key: str = Field(description="A single key to hold or release")
    expected_window: str = Field(default="")

    @field_validator("key")
    @classmethod
    def _check(cls, v: str) -> str:
        key = _normalise(v)
        if key not in ALLOWED_KEYS:
            raise ValueError(f"'{key}' is not an allowed key")
        if key in _UNHOLDABLE:
            raise ValueError(f"'{key}' may not be held; use press_hotkey instead")
        return key


@registry.register(
    "key_down",
    description="Hold a key down until key_up releases it (e.g. shift for range select)",
    params_model=HoldParams,
    permission_level=RiskLevel.MODERATE,
    category="input",
    requires_focus=True,
    example='key_down({"key": "shift", "expected_window": "Notepad"})',
    # A held key whose key_up is lost to a dropped link stays held.
    scope=ExecutionScope.LOCAL,
)
async def _key_down(params: HoldParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PYAUTOGUI_OK:
            return ToolResult.fail("pyautogui is not available")
        if params.key in _HELD:
            return ToolResult.ok(f"'{params.key}' is already held", key=params.key)

        ok, why = await guard_focus(params.expected_window)
        if not ok:
            return ToolResult.fail(why)

        await asyncio.to_thread(pyautogui.keyDown, params.key)
        _HELD.add(params.key)
        return ToolResult.ok(f"Holding {params.key}", key=params.key, held=sorted(_HELD))

    return await timed(run)


@registry.register(
    "key_up",
    description="Release a key previously held by key_down",
    params_model=HoldParams,
    permission_level=RiskLevel.MODERATE,
    category="input",
    requires_focus=False,
    example='key_up({"key": "shift"})',
    scope=ExecutionScope.LOCAL,
)
async def _key_up(params: HoldParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PYAUTOGUI_OK:
            return ToolResult.fail("pyautogui is not available")
        if params.key not in _HELD:
            return ToolResult.fail(f"'{params.key}' is not currently held")

        await asyncio.to_thread(pyautogui.keyUp, params.key)
        _HELD.discard(params.key)
        return ToolResult.ok(f"Released {params.key}", key=params.key, held=sorted(_HELD))

    return await timed(run)


class HotkeyParams(BaseModel):
    keys: list[str] = Field(
        default_factory=list, description="Keys to press together, e.g. ['ctrl', 's']"
    )
    shortcut: str = Field(
        default="", description=f"Named shortcut: {', '.join(_COMMON_HOTKEYS)}"
    )
    expected_window: str = Field(default="")

    @field_validator("keys")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        keys = [_normalise(k) for k in v if str(k).strip()]
        if len(keys) > 4:
            raise ValueError("a hotkey may combine at most 4 keys")
        for key in keys:
            if key not in ALLOWED_KEYS:
                raise ValueError(f"'{key}' is not an allowed key")
        return keys


def _reject_forbidden(keys: list[str]) -> str | None:
    combo = frozenset(keys)
    for forbidden in FORBIDDEN_HOTKEYS:
        if forbidden.issubset(combo):
            return "+".join(sorted(forbidden))
    return None


@registry.register(
    "press_hotkey",
    description="Press a key combination such as ctrl+s, or a named shortcut like 'save'",
    params_model=HotkeyParams,
    permission_level=RiskLevel.MODERATE,
    category="input",
    requires_focus=True,
    example='press_hotkey({"shortcut": "save", "expected_window": "Notepad"})',
)
async def _press_hotkey(params: HotkeyParams) -> ToolResult:
    async def run() -> ToolResult:
        if not _PYAUTOGUI_OK:
            return ToolResult.fail("pyautogui is not available")

        keys = list(params.keys)
        if params.shortcut:
            named = _COMMON_HOTKEYS.get(params.shortcut.strip().lower())
            if named is None:
                return ToolResult.fail(
                    f"Unknown shortcut '{params.shortcut}'. "
                    f"Known: {', '.join(sorted(_COMMON_HOTKEYS))}"
                )
            keys = list(named)

        if not keys:
            return ToolResult.fail("no keys supplied")

        forbidden = _reject_forbidden(keys)
        if forbidden:
            return ToolResult.fail(
                f"'{forbidden}' is a reserved system shortcut that Nexus will not send"
            )

        ok, why = await guard_focus(params.expected_window)
        if not ok:
            return ToolResult.fail(why)

        await asyncio.to_thread(lambda: pyautogui.hotkey(*keys))
        await asyncio.sleep(0.25)
        shot = await observer.capture()
        return ToolResult(
            success=True,
            message=f"Pressed {'+'.join(keys)}",
            data={"keys": keys},
            evidence=shot.path,
        )

    return await timed(run)
