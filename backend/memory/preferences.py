"""Long-term user preferences.

Only keys on the allow-list can be written, and every value is type-checked
before it lands on disk. The AI never writes here directly — the API does, in
response to a user action.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Callable

from app.config import settings
from memory.integrity import stamp, verify

log = logging.getLogger("nexus.preferences")


def _in_range(low: float, high: float) -> Callable[[Any], bool]:
    def check(value: Any) -> bool:
        return isinstance(value, (int, float)) and low <= float(value) <= high

    return check


def _one_of(*options: str) -> Callable[[Any], bool]:
    def check(value: Any) -> bool:
        return isinstance(value, str) and value in options

    return check


#: key -> validator. Anything not listed here is rejected.
ALLOWED: dict[str, Callable[[Any], bool]] = {
    "preferred_browser": _one_of("chrome", "edge", "firefox"),
    "preferred_search_engine": _one_of("google", "bing", "duckduckgo", "youtube"),
    "speak_responses": lambda v: isinstance(v, bool),
    "confirm_moderate_actions": lambda v: isinstance(v, bool),
    "tts_rate": _in_range(80, 320),
    "tts_voice": lambda v: isinstance(v, str) and len(v) <= 120,
    "theme": _one_of("cortex-void", "light"),
    "screenshot_scale": _in_range(0.2, 1.0),
}

DEFAULTS: dict[str, Any] = {
    "preferred_browser": "chrome",
    "preferred_search_engine": "google",
    "speak_responses": True,
    "confirm_moderate_actions": False,
    "tts_rate": 185,
    "tts_voice": "",
    "theme": "cortex-void",
    "screenshot_scale": 0.5,
}


class Preferences:
    def __init__(self) -> None:
        self._values: dict[str, Any] = dict(DEFAULTS)
        self._lock = threading.Lock()
        self._loaded = False

    @property
    def path(self):  # noqa: ANN201
        return settings.memory_dir / "preferences.json"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            if not self.path.exists():
                return
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("could not read preferences: %s", exc)
            return

        if not verify(payload):
            log.warning("preferences failed their integrity check; using defaults")
            return

        for key, value in payload.items():
            if key.startswith("_"):
                continue
            validator = ALLOWED.get(key)
            if validator is not None and validator(value):
                self._values[key] = value

    def all(self) -> dict[str, Any]:
        self._ensure_loaded()
        with self._lock:
            return dict(self._values)

    def get(self, key: str, default: Any = None) -> Any:
        self._ensure_loaded()
        with self._lock:
            return self._values.get(key, default if default is not None else DEFAULTS.get(key))

    def set(self, key: str, value: Any) -> tuple[bool, str]:
        """Validate and persist one preference. Returns (ok, reason)."""
        self._ensure_loaded()
        validator = ALLOWED.get(key)
        if validator is None:
            return False, f"'{key}' is not a writable preference"
        if not validator(value):
            return False, f"'{value!r}' is not a valid value for '{key}'"

        with self._lock:
            self._values[key] = value
            snapshot = dict(self._values)

        try:
            self.path.write_text(
                json.dumps(stamp(snapshot), indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError as exc:
            return False, f"could not save preferences: {exc}"
        return True, ""

    def update(self, values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        applied: dict[str, Any] = {}
        errors: list[str] = []
        for key, value in values.items():
            ok, reason = self.set(key, value)
            if ok:
                applied[key] = value
            else:
                errors.append(reason)
        return applied, errors

    def reset(self) -> None:
        with self._lock:
            self._values = dict(DEFAULTS)
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass


preferences = Preferences()
