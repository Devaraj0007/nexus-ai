"""Speech-to-text behind a provider abstraction.

Two working paths ship by default:

* **browser** — the client performs recognition with the Web Speech API and
  posts the transcript. No model download, works offline-ish in Chrome/Edge,
  and it is the default because it needs nothing installed on the server.
* **faster-whisper** — fully local server-side transcription of recorded audio.
  Used automatically when the package is installed.

`auto` picks whisper if present, otherwise browser. Swapping in a cloud ASR
means adding one class here; nothing else changes.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import settings

log = logging.getLogger("nexus.stt")


@dataclass
class Transcript:
    text: str
    confidence: float = 0.0
    provider: str = ""
    language: str = ""
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": self.confidence,
            "provider": self.provider,
            "language": self.language,
            "duration_ms": self.duration_ms,
        }


class STTProvider(ABC):
    name: str = "abstract"
    #: True when recognition happens on the client rather than here.
    client_side: bool = False

    @property
    @abstractmethod
    def available(self) -> bool: ...

    @abstractmethod
    async def transcribe(self, audio_path: Path) -> Transcript: ...


class BrowserSTT(STTProvider):
    """Recognition happens in the browser; the server only accepts the text."""

    name = "browser"
    client_side = True

    @property
    def available(self) -> bool:
        return True

    async def transcribe(self, audio_path: Path) -> Transcript:
        raise RuntimeError(
            "The browser provider does not transcribe server-side audio. "
            "Post the recognised text to /api/voice/transcript instead, or install "
            "faster-whisper for local transcription."
        )


class FasterWhisperSTT(STTProvider):
    """Local Whisper inference. Only used when the package is installed."""

    name = "faster-whisper"

    def __init__(self, model_size: str = "base.en") -> None:
        self._model: Any = None
        self._model_size = model_size
        self._checked = False
        self._ok = False
        self._lock = asyncio.Lock()

    @property
    def available(self) -> bool:
        if self._checked:
            return self._ok
        self._checked = True
        try:
            import faster_whisper  # type: ignore  # noqa: F401

            self._ok = True
        except Exception:  # noqa: BLE001 - optional dependency
            self._ok = False
        return self._ok

    def _load_sync(self) -> Any:
        from faster_whisper import WhisperModel  # type: ignore

        return WhisperModel(self._model_size, device="cpu", compute_type="int8")

    async def transcribe(self, audio_path: Path) -> Transcript:
        if not self.available:
            raise RuntimeError("faster-whisper is not installed")

        async with self._lock:
            if self._model is None:
                log.info("loading whisper model '%s' (first run downloads it)", self._model_size)
                self._model = await asyncio.to_thread(self._load_sync)

        def _run() -> Transcript:
            segments, info = self._model.transcribe(str(audio_path), beam_size=1, vad_filter=True)
            text = " ".join(segment.text.strip() for segment in segments).strip()
            return Transcript(
                text=text,
                confidence=float(getattr(info, "language_probability", 0.0) or 0.0),
                provider=self.name,
                language=str(getattr(info, "language", "") or ""),
                duration_ms=int(float(getattr(info, "duration", 0.0) or 0.0) * 1000),
            )

        return await asyncio.to_thread(_run)


_PROVIDERS: dict[str, type[STTProvider]] = {
    "browser": BrowserSTT,
    "faster-whisper": FasterWhisperSTT,
    "whisper": FasterWhisperSTT,
}

_instance: STTProvider | None = None


def get_stt() -> STTProvider:
    global _instance
    if _instance is not None:
        return _instance

    requested = (settings.stt_provider or "auto").strip().lower()

    if requested == "auto":
        whisper = FasterWhisperSTT()
        _instance = whisper if whisper.available else BrowserSTT()
        return _instance

    cls = _PROVIDERS.get(requested)
    if cls is not None:
        candidate = cls()
        if candidate.available:
            _instance = candidate
            return _instance
        log.warning("STT provider '%s' is unavailable; falling back to browser", requested)

    _instance = BrowserSTT()
    return _instance


def reset_stt() -> None:
    global _instance
    _instance = None
