"""Text-to-speech behind a provider abstraction.

Providers, in order of preference:

* **sapi** — Windows SAPI5 through COM. Offline, always present on Windows.
* **pyttsx3** — cross-platform wrapper, used when COM is unavailable.
* **null** — logs instead of speaking, so headless tests never block.

Adding a cloud voice later means adding one class and registering it.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from abc import ABC, abstractmethod
from typing import Any

from app.config import settings

log = logging.getLogger("nexus.tts")

_MAX_SPEECH_CHARS = 1200


class TTSProvider(ABC):
    name: str = "abstract"

    @property
    @abstractmethod
    def available(self) -> bool: ...

    @abstractmethod
    def speak_sync(self, text: str) -> None: ...

    @abstractmethod
    def voices(self) -> list[dict[str, Any]]: ...

    async def speak(self, text: str) -> bool:
        clean = (text or "").strip()[:_MAX_SPEECH_CHARS]
        if not clean or not self.available:
            return False
        try:
            await asyncio.to_thread(self.speak_sync, clean)
            return True
        except Exception as exc:  # noqa: BLE001 - speech must never break a task
            log.warning("%s speech failed: %s", self.name, exc)
            return False


class SapiTTS(TTSProvider):
    """Windows SAPI5 via COM. Each utterance gets its own apartment."""

    name = "sapi"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._checked = False
        self._ok = False

    @property
    def available(self) -> bool:
        if self._checked:
            return self._ok
        self._checked = True
        try:
            import pythoncom  # type: ignore
            import win32com.client  # type: ignore

            pythoncom.CoInitialize()
            try:
                win32com.client.Dispatch("SAPI.SpVoice")
                self._ok = True
            finally:
                pythoncom.CoUninitialize()
        except Exception as exc:  # noqa: BLE001
            log.info("SAPI unavailable: %s", exc)
            self._ok = False
        return self._ok

    def _voice_object(self, dispatch: Any) -> Any | None:
        wanted = (settings.tts_voice or "").strip().lower()
        if not wanted:
            return None
        try:
            for token in dispatch.GetVoices():
                if wanted in token.GetDescription().lower():
                    return token
        except Exception:  # noqa: BLE001
            return None
        return None

    def speak_sync(self, text: str) -> None:
        import pythoncom  # type: ignore
        import win32com.client  # type: ignore

        with self._lock:
            pythoncom.CoInitialize()
            try:
                voice = win32com.client.Dispatch("SAPI.SpVoice")
                # SAPI rate is -10..10; map from words-per-minute-ish setting.
                voice.Rate = max(-10, min(10, int((settings.tts_rate - 185) / 20)))
                chosen = self._voice_object(voice)
                if chosen is not None:
                    voice.Voice = chosen
                voice.Speak(text)
            finally:
                pythoncom.CoUninitialize()

    def voices(self) -> list[dict[str, Any]]:
        if not self.available:
            return []
        import pythoncom  # type: ignore
        import win32com.client  # type: ignore

        out: list[dict[str, Any]] = []
        pythoncom.CoInitialize()
        try:
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            for index, token in enumerate(voice.GetVoices()):
                out.append({"index": index, "name": token.GetDescription()})
        except Exception as exc:  # noqa: BLE001
            log.debug("could not enumerate voices: %s", exc)
        finally:
            pythoncom.CoUninitialize()
        return out


class Pyttsx3TTS(TTSProvider):
    name = "pyttsx3"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._checked = False
        self._ok = False

    @property
    def available(self) -> bool:
        if self._checked:
            return self._ok
        self._checked = True
        try:
            import pyttsx3  # type: ignore

            engine = pyttsx3.init()
            engine.stop()
            self._ok = True
        except Exception as exc:  # noqa: BLE001
            log.info("pyttsx3 unavailable: %s", exc)
            self._ok = False
        return self._ok

    def speak_sync(self, text: str) -> None:
        import pyttsx3  # type: ignore

        with self._lock:
            engine = pyttsx3.init()
            try:
                engine.setProperty("rate", settings.tts_rate)
                engine.say(text)
                engine.runAndWait()
            finally:
                engine.stop()

    def voices(self) -> list[dict[str, Any]]:
        if not self.available:
            return []
        import pyttsx3  # type: ignore

        engine = pyttsx3.init()
        try:
            return [
                {"index": i, "name": getattr(v, "name", str(v))}
                for i, v in enumerate(engine.getProperty("voices"))
            ]
        finally:
            engine.stop()


class NullTTS(TTSProvider):
    name = "null"

    @property
    def available(self) -> bool:
        return True

    def speak_sync(self, text: str) -> None:
        log.info("[tts disabled] %s", text[:200])

    def voices(self) -> list[dict[str, Any]]:
        return []


_PROVIDERS: dict[str, type[TTSProvider]] = {
    "sapi": SapiTTS,
    "pyttsx3": Pyttsx3TTS,
    "none": NullTTS,
    "null": NullTTS,
}

_instance: TTSProvider | None = None


def get_tts() -> TTSProvider:
    """Return the configured provider, falling back down the chain."""
    global _instance
    if _instance is not None:
        return _instance

    requested = (settings.tts_provider or "sapi").strip().lower()
    order = [requested] + [k for k in ("sapi", "pyttsx3", "none") if k != requested]

    for key in order:
        cls = _PROVIDERS.get(key)
        if cls is None:
            continue
        candidate = cls()
        if candidate.available:
            if key != requested:
                log.info("TTS provider '%s' unavailable; using '%s'", requested, key)
            _instance = candidate
            return _instance

    _instance = NullTTS()
    return _instance


def reset_tts() -> None:
    global _instance
    _instance = None
