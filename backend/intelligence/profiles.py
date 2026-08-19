"""Application profiles and strategy identifiers (phase 11, steps 15 and 20).

Nexus already knows *how* to drive an application. What it has never recorded
is which way works best for which application — that Chrome exposes a DOM and
Notepad does not, that a custom-drawn app needs pixels, that Explorer answers
to keyboard shortcuts more reliably than to clicks.

This module is the data model for that knowledge. Phase 11 seeds it from what
the codebase already demonstrably does; **Phase 17 will learn it**. The
distinction matters: nothing here adapts at runtime, and the seeded ordering is
a documented starting point, not a measurement.

Strategy identifiers exist for the same reason. `chrome_dom_search` and
`notepad_keyboard_open` are the labels a future ranking model groups outcomes
by, so they have to be stable and generated the same way every time — which is
why `strategy_id` is a pure function of application, method and intent rather
than something each call site composes by hand.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from app.config import settings

log = logging.getLogger("nexus.intelligence.profiles")


class ObservationSource(str, Enum):
    """How Nexus can find out what an application is showing.

    Ordered by reliability, which is the same ordering `agent.strategy` walks:
    structural sources tell us what a control *is*; pixels make us guess.
    """

    DOM = "dom"
    ACCESSIBILITY = "accessibility"
    APPLICATION_API = "application_api"
    OCR = "ocr"
    VISION = "vision"
    WINDOW_METADATA = "window_metadata"
    SYSTEM_API = "system_api"


class ActionMethod(str, Enum):
    DOM = "dom"
    ACCESSIBILITY = "accessibility"
    KEYBOARD = "keyboard"
    MOUSE = "mouse"
    SHELL_FREE_LAUNCH = "launch"  # resolve a name to an executable; never a shell


_SLUG = re.compile(r"[^a-z0-9]+")


def _slug(text: str) -> str:
    # The executable suffix is stripped here rather than at call sites: a task
    # reporting "msedge.exe" and one reporting "msedge" are the same
    # application, and letting both through produced two labels for one
    # strategy — which defeats the point of grouping outcomes by it.
    cleaned = (text or "").strip().lower().removesuffix(".exe")
    return _SLUG.sub("_", cleaned).strip("_") or "unknown"


def strategy_id(application: str, method: str, intent: str) -> str:
    """The stable label a future ranking model groups outcomes by.

    `chrome` + `dom` + `search` -> `chrome_dom_search`.
    """
    return f"{_slug(application)}_{_slug(method)}_{_slug(intent)}"


@dataclass
class StrategyRecord:
    """One observed use of a strategy. Facts only — no scoring."""

    strategy: str
    application: str
    method: str
    result: str  # success | failure | skipped
    latency_ms: int = 0
    verified: str = "unknown"  # pass | fail | uncertain | unknown
    observation_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "application": self.application,
            "method": self.method,
            "result": self.result,
            "latency_ms": self.latency_ms,
            "verified": self.verified,
            "observation_source": self.observation_source,
        }


@dataclass
class ApplicationProfile:
    """What Nexus knows about driving one application."""

    name: str
    display: str = ""
    #: Most reliable first. Consulted in order.
    observation_sources: list[ObservationSource] = field(default_factory=list)
    action_methods: list[ActionMethod] = field(default_factory=list)
    known_ui_patterns: list[str] = field(default_factory=list)
    known_failure_patterns: list[str] = field(default_factory=list)
    #: Free-form notes a later phase can attach learned data to.
    strategy_metadata: dict[str, Any] = field(default_factory=dict)
    #: True when this came from the seed table rather than from observation.
    seeded: bool = True

    @property
    def preferred_observation(self) -> ObservationSource | None:
        return self.observation_sources[0] if self.observation_sources else None

    @property
    def preferred_method(self) -> ActionMethod | None:
        return self.action_methods[0] if self.action_methods else None

    def strategy_for(self, intent: str) -> str:
        method = self.preferred_method.value if self.preferred_method else "unknown"
        return strategy_id(self.name, method, intent)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display": self.display or self.name,
            "observation_sources": [s.value for s in self.observation_sources],
            "action_methods": [m.value for m in self.action_methods],
            "known_ui_patterns": self.known_ui_patterns,
            "known_failure_patterns": self.known_failure_patterns,
            "strategy_metadata": self.strategy_metadata,
            "seeded": self.seeded,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ApplicationProfile":
        def _enum(values: Any, enum_cls: Any) -> list[Any]:
            out = []
            for v in values or []:
                try:
                    out.append(enum_cls(v))
                except ValueError:
                    continue
            return out

        return cls(
            name=str(data.get("name", "")),
            display=str(data.get("display", "")),
            observation_sources=_enum(data.get("observation_sources"), ObservationSource),
            action_methods=_enum(data.get("action_methods"), ActionMethod),
            known_ui_patterns=list(data.get("known_ui_patterns") or []),
            known_failure_patterns=list(data.get("known_failure_patterns") or []),
            strategy_metadata=dict(data.get("strategy_metadata") or {}),
            seeded=bool(data.get("seeded", True)),
        )


#: The generic profile: what to do for an application we know nothing about.
#: Structural first, pixels last, exactly like `agent.strategy`.
DEFAULT_PROFILE = ApplicationProfile(
    name="unknown",
    display="Unrecognised application",
    observation_sources=[
        ObservationSource.ACCESSIBILITY,
        ObservationSource.WINDOW_METADATA,
        ObservationSource.OCR,
        ObservationSource.VISION,
    ],
    action_methods=[ActionMethod.ACCESSIBILITY, ActionMethod.KEYBOARD, ActionMethod.MOUSE],
)


def _seed() -> dict[str, ApplicationProfile]:
    """Starting knowledge, from what the codebase already demonstrably does.

    Not measurements. Phase 17 replaces these orderings with learned ones; the
    `seeded` flag is what will tell the two apart.
    """
    browser = ApplicationProfile(
        name="chrome",
        display="Google Chrome",
        observation_sources=[
            ObservationSource.DOM,
            ObservationSource.ACCESSIBILITY,
            ObservationSource.OCR,
            ObservationSource.VISION,
        ],
        action_methods=[ActionMethod.DOM, ActionMethod.KEYBOARD, ActionMethod.MOUSE],
        known_ui_patterns=["omnibox", "tab strip", "search results list"],
        known_failure_patterns=[
            "cookie or consent prompt instead of results",
            "CAPTCHA challenge",
            "result container class names change without notice",
        ],
    )
    edge = ApplicationProfile(
        name="msedge",
        display="Microsoft Edge",
        observation_sources=list(browser.observation_sources),
        action_methods=list(browser.action_methods),
        known_ui_patterns=list(browser.known_ui_patterns),
        known_failure_patterns=list(browser.known_failure_patterns),
    )
    notepad = ApplicationProfile(
        name="notepad",
        display="Notepad",
        observation_sources=[ObservationSource.ACCESSIBILITY, ObservationSource.WINDOW_METADATA],
        action_methods=[ActionMethod.KEYBOARD, ActionMethod.ACCESSIBILITY],
        known_ui_patterns=["single edit control", "save dialog"],
        known_failure_patterns=["unsaved-changes dialog blocks close"],
    )
    calculator = ApplicationProfile(
        name="calculator",
        display="Calculator",
        observation_sources=[ObservationSource.ACCESSIBILITY],
        action_methods=[ActionMethod.ACCESSIBILITY, ActionMethod.MOUSE],
        known_ui_patterns=["numeric keypad", "display field"],
        known_failure_patterns=["UWP window takes a moment to appear after launch"],
    )
    explorer = ApplicationProfile(
        name="explorer",
        display="File Explorer",
        observation_sources=[ObservationSource.ACCESSIBILITY, ObservationSource.SYSTEM_API],
        action_methods=[ActionMethod.KEYBOARD, ActionMethod.ACCESSIBILITY],
        known_ui_patterns=["address bar", "file list view"],
        known_failure_patterns=["a new window may steal focus from the agent"],
    )
    code = ApplicationProfile(
        name="code",
        display="Visual Studio Code",
        observation_sources=[
            # Electron: the accessibility tree is thin, so pixels matter more
            # here than for a native Win32 app.
            ObservationSource.ACCESSIBILITY,
            ObservationSource.OCR,
            ObservationSource.VISION,
        ],
        action_methods=[ActionMethod.KEYBOARD, ActionMethod.MOUSE],
        known_ui_patterns=["command palette", "explorer sidebar"],
        known_failure_patterns=["Electron exposes a shallow UI Automation tree"],
    )

    return {p.name: p for p in (browser, edge, notepad, calculator, explorer, code)}


class ProfileRegistry:
    """Application profiles, seeded and persisted."""

    def __init__(self) -> None:
        self._profiles: dict[str, ApplicationProfile] = _seed()
        self._lock = threading.Lock()
        self._loaded = False

    @property
    def path(self) -> Path:
        return settings.data_dir / "profiles" / "applications.json"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("could not read application profiles: %s", exc)
            return
        for entry in data.get("profiles", []):
            try:
                profile = ApplicationProfile.from_dict(entry)
            except Exception:  # noqa: BLE001 - one bad row must not lose the rest
                continue
            if profile.name:
                self._profiles[profile.name] = profile

    def _normalise(self, name: str) -> str:
        return _slug(str(name).lower().removesuffix(".exe"))

    def get(self, application: str) -> ApplicationProfile:
        """The profile for an application, or the generic one.

        Never returns None: an unrecognised application still needs a documented
        way to be driven, and silently having no strategy is how coordinate
        clicking creeps back in.
        """
        self._ensure_loaded()
        key = self._normalise(application)
        with self._lock:
            if key in self._profiles:
                return self._profiles[key]
            # "chrome.exe", "Google Chrome" and "chrome" are one application.
            for name, profile in self._profiles.items():
                if key.startswith(name) or name in key:
                    return profile
        return DEFAULT_PROFILE

    def known(self, application: str) -> bool:
        return self.get(application) is not DEFAULT_PROFILE

    def upsert(self, profile: ApplicationProfile) -> None:
        self._ensure_loaded()
        with self._lock:
            self._profiles[self._normalise(profile.name)] = profile

    def all(self) -> list[ApplicationProfile]:
        self._ensure_loaded()
        with self._lock:
            return [self._profiles[k] for k in sorted(self._profiles)]

    def save(self) -> None:
        self._ensure_loaded()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"profiles": [p.to_dict() for p in self.all()]}, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            log.warning("could not save application profiles: %s", exc)

    def reset(self) -> None:
        with self._lock:
            self._profiles = _seed()
            self._loaded = True


profiles = ProfileRegistry()
