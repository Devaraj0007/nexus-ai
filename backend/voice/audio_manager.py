"""Microphone capture and simple voice-activity detection.

Used by the server-side speech path. When the browser does the recognition
instead (the default), none of this is needed — but device enumeration is
still exposed so the settings panel can show what hardware exists.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import wave
from pathlib import Path
from typing import Any

from app.config import settings

log = logging.getLogger("nexus.audio")

SAMPLE_RATE = 16_000
CHANNELS = 1
FRAME_MS = 30

try:
    import numpy as np  # type: ignore
    import sounddevice as sd  # type: ignore

    _AUDIO_OK = True
except Exception as _exc:  # noqa: BLE001
    log.info("audio capture unavailable: %s", _exc)
    _AUDIO_OK = False


class AudioManager:
    @property
    def available(self) -> bool:
        return _AUDIO_OK

    def devices(self) -> dict[str, Any]:
        if not _AUDIO_OK:
            return {"available": False, "input": [], "output": []}
        try:
            all_devices = sd.query_devices()
            default_in, default_out = sd.default.device
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "error": str(exc), "input": [], "output": []}

        inputs, outputs = [], []
        for index, device in enumerate(all_devices):
            entry = {
                "index": index,
                "name": device.get("name", ""),
                "channels_in": device.get("max_input_channels", 0),
                "channels_out": device.get("max_output_channels", 0),
            }
            if entry["channels_in"] > 0:
                inputs.append(entry | {"default": index == default_in})
            if entry["channels_out"] > 0:
                outputs.append(entry | {"default": index == default_out})
        return {"available": True, "input": inputs, "output": outputs}

    @staticmethod
    def _rms(block: Any) -> float:
        if block.size == 0:
            return 0.0
        return float(math.sqrt(float((block.astype("float64") ** 2).mean())))

    def record_until_silence_sync(
        self,
        *,
        max_seconds: float = 12.0,
        silence_seconds: float = 1.2,
        threshold: float = 450.0,
        warmup_seconds: float = 0.4,
    ) -> Path | None:
        """Record from the default mic until the speaker stops."""
        if not _AUDIO_OK:
            raise RuntimeError("audio capture is not available on this machine")

        frame_samples = int(SAMPLE_RATE * FRAME_MS / 1000)
        collected: list[Any] = []
        started = time.time()
        last_voice = None
        heard_voice = False

        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="int16", blocksize=frame_samples
        ) as stream:
            while time.time() - started < max_seconds:
                block, _overflow = stream.read(frame_samples)
                collected.append(block.copy())
                level = self._rms(block)
                now = time.time()

                if now - started < warmup_seconds:
                    continue
                if level >= threshold:
                    heard_voice = True
                    last_voice = now
                elif heard_voice and last_voice and (now - last_voice) >= silence_seconds:
                    break

        if not heard_voice or not collected:
            return None

        audio = np.concatenate(collected, axis=0)
        path = settings.data_dir / "audio"
        path.mkdir(parents=True, exist_ok=True)
        target = path / f"capture-{int(time.time() * 1000)}.wav"

        with wave.open(str(target), "wb") as fh:
            fh.setnchannels(CHANNELS)
            fh.setsampwidth(2)
            fh.setframerate(SAMPLE_RATE)
            fh.writeframes(audio.tobytes())

        self._prune(path)
        return target

    async def record_until_silence(self, **kwargs: Any) -> Path | None:
        return await asyncio.to_thread(self.record_until_silence_sync, **kwargs)

    @staticmethod
    def _prune(directory: Path, keep: int = 20) -> None:
        try:
            files = sorted(directory.glob("capture-*.wav"), key=lambda p: p.stat().st_mtime)
            for old in files[: max(0, len(files) - keep)]:
                old.unlink(missing_ok=True)
        except OSError:
            pass


audio_manager = AudioManager()
