"""Speech and audio perception (phase 16, step 16.6 support).

Two providers, both thin on purpose.

`SpeechPerception` is the phase 16 face of `voice.speech_to_text`, which
already owns provider selection (local faster-whisper when installed, browser
recognition otherwise). Recognition is not re-implemented here; what this adds
is the standard envelope, so a caller fusing a transcript with what is on
screen handles one result type rather than two.

`AudioSignal` measures the waveform itself: duration, peak and RMS level, and
whether anything above the noise floor was said. That is a real measurement
from the file's own samples — it exists so "I heard nothing" and "I heard
something I could not transcribe" are distinguishable, which is the difference
between asking the operator to repeat and telling them the microphone is dead.

Both are local by default and stay that way: a recording of the operator
speaking is classed as input under the local-first policy, in the same sense
keystrokes are, so it is never sent anywhere.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import wave
from pathlib import Path

from perception.contracts import (
    AudioModel,
    Modality,
    PerceptionResult,
    SpeechModel,
    registry,
)
from perception.privacy import PerceptionSource, local_only

log = logging.getLogger("nexus.perception.audio")

#: Normalised RMS below this is a room with nobody talking in it.
SILENCE_RMS = 0.01


class SpeechPerception(SpeechModel):
    """Transcription through the provider `voice.speech_to_text` selected."""

    name = "speech.stt"
    version = "1"
    description = "Speech-to-text through the configured Nexus STT provider"

    @property
    def available(self) -> bool:
        from voice.speech_to_text import get_stt

        provider = get_stt()
        # A client-side provider cannot transcribe a file on the server; it is
        # available to the browser, not to this interface.
        return provider.available and not provider.client_side

    @property
    def local(self) -> bool:  # type: ignore[override]
        return local_only(PerceptionSource.MICROPHONE)

    async def transcribe(self, audio_path: str | Path) -> PerceptionResult:
        from voice.speech_to_text import get_stt

        provider = get_stt()
        if provider.client_side:
            return PerceptionResult.unavailable(
                Modality.SPEECH,
                self.name,
                f"the '{provider.name}' provider recognises speech in the browser; "
                "post the recognised text instead, or install faster-whisper",
            )
        if not provider.available:
            return PerceptionResult.unavailable(
                Modality.SPEECH, self.name, f"the '{provider.name}' provider is unavailable"
            )

        path = Path(audio_path)
        if not path.is_file():
            return PerceptionResult.failed(
                Modality.SPEECH, self.name, f"no such recording: {path.name}"
            )

        started = time.perf_counter()
        try:
            transcript = await provider.transcribe(path)
        except Exception as exc:  # noqa: BLE001
            return PerceptionResult.failed(
                Modality.SPEECH, self.name, f"{type(exc).__name__}: {exc}"
            )
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        text = (transcript.text or "").strip()
        if not text:
            return PerceptionResult.of(
                Modality.SPEECH,
                self.name,
                {"text": "", "recognised": False},
                confidence=None,
                metadata={
                    "provider": transcript.provider,
                    "latency_ms": elapsed_ms,
                    "detail": "nothing was recognised in this recording",
                },
            )

        # A provider that reports 0.0 has reported nothing, not "no confidence".
        confidence = transcript.confidence if transcript.confidence > 0 else None
        return PerceptionResult.of(
            Modality.SPEECH,
            self.name,
            {"text": text, "recognised": True, "language": transcript.language},
            confidence=confidence,
            metadata={
                "provider": transcript.provider,
                "latency_ms": elapsed_ms,
                "audio_duration_ms": transcript.duration_ms,
                "local": True,
            },
        )


class AudioSignal(AudioModel):
    """Waveform measurement: how long, how loud, and whether anyone spoke."""

    name = "audio.signal"
    version = "1"
    description = "Duration, peak and RMS level of a recording"

    @property
    def available(self) -> bool:
        try:
            import numpy  # type: ignore  # noqa: F401
        except Exception:  # noqa: BLE001
            return False
        return True

    async def analyse(self, audio_path: str | Path) -> PerceptionResult:
        if not self.available:
            return PerceptionResult.unavailable(
                Modality.AUDIO, self.name, "numpy is not installed"
            )
        path = Path(audio_path)
        if not path.is_file():
            return PerceptionResult.failed(
                Modality.AUDIO, self.name, f"no such recording: {path.name}"
            )
        return await asyncio.to_thread(self._analyse_sync, path)

    def _analyse_sync(self, path: Path) -> PerceptionResult:
        import numpy  # type: ignore

        try:
            with contextlib.closing(wave.open(str(path), "rb")) as handle:
                channels = handle.getnchannels()
                width = handle.getsampwidth()
                rate = handle.getframerate()
                frames = handle.getnframes()
                raw = handle.readframes(frames)
        except (wave.Error, OSError) as exc:
            return PerceptionResult.failed(
                Modality.AUDIO, self.name, f"not a readable WAV file: {exc}"
            )

        dtype = {1: numpy.int8, 2: numpy.int16, 4: numpy.int32}.get(width)
        if dtype is None or rate <= 0:
            return PerceptionResult.failed(
                Modality.AUDIO, self.name, f"unsupported sample width: {width} bytes"
            )

        samples = numpy.frombuffer(raw, dtype=dtype).astype(numpy.float64)
        if samples.size == 0:
            return PerceptionResult.of(
                Modality.AUDIO,
                self.name,
                {"duration_ms": 0, "rms": 0.0, "peak": 0.0, "speech_present": False},
                confidence=None,
                metadata={"detail": "the recording contains no samples"},
            )

        ceiling = float(numpy.iinfo(dtype).max)
        normalised = samples / ceiling
        rms = float(numpy.sqrt(numpy.mean(numpy.square(normalised))))
        peak = float(numpy.max(numpy.abs(normalised)))
        duration_ms = int(frames / rate * 1000)

        return PerceptionResult.of(
            Modality.AUDIO,
            self.name,
            {
                "duration_ms": duration_ms,
                "rms": round(rms, 5),
                "peak": round(peak, 5),
                # Level, not speech detection. It says the microphone heard
                # something, which is all a waveform can honestly say.
                "speech_present": rms >= SILENCE_RMS,
            },
            confidence=None,
            metadata={
                "sample_rate": rate,
                "channels": channels,
                "sample_width_bytes": width,
                "silence_threshold_rms": SILENCE_RMS,
            },
        )


speech = SpeechPerception()
signal = AudioSignal()
registry.register(speech)
registry.register(signal)
