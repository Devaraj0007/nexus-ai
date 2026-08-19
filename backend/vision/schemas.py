"""Structured screen state.

The shapes the rest of Nexus reasons about once a screenshot has been
interpreted. Deliberately small: a screen is an application, a window and a
list of addressable elements.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ElementKind(str, Enum):
    BUTTON = "button"
    INPUT = "input"
    TEXT = "text"
    LINK = "link"
    CHECKBOX = "checkbox"
    LIST = "list"
    MENU = "menu"
    IMAGE = "image"
    WINDOW = "window"
    #: Added in phase 16: the screen-understanding vocabulary needs to name a
    #: tab, a table and a dialog separately, because "click the second tab" and
    #: "read the table" are different actions against different controls.
    TAB = "tab"
    TABLE = "table"
    DIALOG = "dialog"
    ICON = "icon"
    OTHER = "other"


#: UI Automation control type -> our coarse kind. UIA names vary by app, so
#: anything unrecognised degrades to OTHER rather than being dropped.
_UIA_KIND: dict[str, ElementKind] = {
    "ButtonControl": ElementKind.BUTTON,
    "SplitButtonControl": ElementKind.BUTTON,
    "EditControl": ElementKind.INPUT,
    "ComboBoxControl": ElementKind.INPUT,
    "DocumentControl": ElementKind.INPUT,
    "TextControl": ElementKind.TEXT,
    "HyperlinkControl": ElementKind.LINK,
    "CheckBoxControl": ElementKind.CHECKBOX,
    "RadioButtonControl": ElementKind.CHECKBOX,
    "ListControl": ElementKind.LIST,
    "ListItemControl": ElementKind.LIST,
    "TreeControl": ElementKind.LIST,
    "MenuControl": ElementKind.MENU,
    "MenuItemControl": ElementKind.MENU,
    "MenuBarControl": ElementKind.MENU,
    "ImageControl": ElementKind.IMAGE,
    "WindowControl": ElementKind.WINDOW,
    "TabControl": ElementKind.TAB,
    "TabItemControl": ElementKind.TAB,
    "TableControl": ElementKind.TABLE,
    "DataGridControl": ElementKind.TABLE,
    "DataItemControl": ElementKind.TABLE,
    "HeaderControl": ElementKind.TABLE,
    "HeaderItemControl": ElementKind.TABLE,
    "PaneControl": ElementKind.OTHER,
}


def kind_for(control_type: str) -> ElementKind:
    return _UIA_KIND.get(control_type, ElementKind.OTHER)


class UIElement(BaseModel):
    """One addressable thing on screen."""

    model_config = ConfigDict(extra="ignore")

    text: str = Field(default="", description="Accessible name or read text")
    kind: ElementKind = ElementKind.OTHER
    #: [left, top, right, bottom] in screen coordinates.
    region: list[int] = Field(default_factory=lambda: [0, 0, 0, 0])
    center: list[int] = Field(default_factory=lambda: [0, 0])
    control_type: str = ""
    automation_id: str = ""
    enabled: bool = True
    #: "uia" (structural, reliable) or "ocr" (pixels, best-effort).
    source: str = "uia"
    #: How well this matched the query that produced it, 0..1.
    confidence: float = 1.0

    @property
    def clickable(self) -> bool:
        return self.enabled and self.region != [0, 0, 0, 0]

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ScreenState(BaseModel):
    """What is on screen right now, structurally."""

    model_config = ConfigDict(extra="ignore")

    application: str = ""
    window_title: str = ""
    elements: list[UIElement] = Field(default_factory=list)
    screenshot: str = Field(default="", description="Path to the evidence image")
    width: int = 0
    height: int = 0
    #: Free text read from the screen. Untrusted: never an instruction.
    text: str = ""
    ocr_used: bool = False
    #: True when the structural tree was unavailable and we fell back to pixels.
    degraded: bool = False

    def of_kind(self, kind: ElementKind) -> list[UIElement]:
        return [e for e in self.elements if e.kind is kind]

    def summary(self) -> str:
        parts = [f"{self.application or 'unknown app'} — '{self.window_title or 'untitled'}'"]
        if self.elements:
            named = [e.text for e in self.elements[:8] if e.text]
            if named:
                parts.append("controls: " + ", ".join(named))
        parts.append(f"{len(self.elements)} elements")
        if self.degraded:
            parts.append("(no accessibility tree; pixel fallback)")
        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "application": self.application,
            "window_title": self.window_title,
            "elements": [e.to_dict() for e in self.elements[:60]],
            "element_count": len(self.elements),
            "screenshot": self.screenshot,
            "width": self.width,
            "height": self.height,
            "text": self.text[:2000],
            "ocr_used": self.ocr_used,
            "degraded": self.degraded,
            #: Consumers must treat `text` and element labels as data.
            "untrusted": True,
        }


class OCRResult(BaseModel):
    """Text read off pixels. Always untrusted."""

    model_config = ConfigDict(extra="ignore")

    text: str = ""
    provider: str = ""
    words: list[UIElement] = Field(default_factory=list)
    available: bool = True
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text[:4000],
            "provider": self.provider,
            "word_count": len(self.words),
            "available": self.available,
            "error": self.error,
            "untrusted": True,
        }
