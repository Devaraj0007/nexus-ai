"""Voice orchestration: the state machine between the mic and the agent.

    IDLE → LISTENING → TRANSCRIBING → THINKING → PLANNING
         → EXECUTING → VERIFYING → COMPLETED | ERROR

The agent graph already emits planning/executing/verifying events, so this
class mirrors them into voice states and handles the two ends: getting a
transcript in and speaking the result out.
"""

from __future__ import annotations

import asyncio
import logging
import re
from enum import Enum
from pathlib import Path
from typing import Any

from agent.events import Event, bus
from agent.state import TaskStatus
from app.config import settings
from security.audit import AuditEvent, audit
from voice.audio_manager import audio_manager
from voice.command_normalizer import is_stop_command, normalise
from voice.speech_to_text import Transcript, get_stt
from voice.text_to_speech import get_tts

log = logging.getLogger("nexus.voice")

#: Below this, a transcript is treated as "not heard" rather than as a command.
#: Providers that report no confidence at all (0.0) are exempt — a missing
#: signal must not be read as a bad one.
MIN_CONFIDENCE = 0.55


class VoiceState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    PLANNING = "planning"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    SPEAKING = "speaking"
    COMPLETED = "completed"
    ERROR = "error"


#: Agent statuses mapped onto voice states.
_STATUS_TO_VOICE = {
    TaskStatus.PLANNING.value: VoiceState.PLANNING,
    TaskStatus.EXECUTING.value: VoiceState.EXECUTING,
    TaskStatus.VERIFYING.value: VoiceState.VERIFYING,
    TaskStatus.RECOVERING.value: VoiceState.EXECUTING,
}

#: Kernel states mapped onto the same voice states (phase 15, step 16). A
#: spoken command and a typed one drive the identical pipeline, so the mic
#: indicator is reading the one execution rather than a voice-only shadow of it.
_KERNEL_STATE_TO_VOICE = {
    "INTENT_ANALYSIS": VoiceState.THINKING,
    "CONTEXT_BUILDING": VoiceState.THINKING,
    "PLANNING": VoiceState.PLANNING,
    "CAPABILITY_RESOLUTION": VoiceState.PLANNING,
    "POLICY_CHECK": VoiceState.PLANNING,
    "WAITING_FOR_PERMISSION": VoiceState.PLANNING,
    "READY": VoiceState.PLANNING,
    "EXECUTING": VoiceState.EXECUTING,
    "OBSERVING": VoiceState.VERIFYING,
    "VERIFYING": VoiceState.VERIFYING,
    "RECOVERING": VoiceState.EXECUTING,
}


class VoiceAgent:
    def __init__(self) -> None:
        self._state = VoiceState.IDLE
        self._listening = False
        self._loop_task: asyncio.Task[None] | None = None
        self._last_transcript: str = ""
        self._wired = False

    # -- state ------------------------------------------------------------
    @property
    def state(self) -> VoiceState:
        return self._state

    @property
    def status(self) -> dict[str, Any]:
        stt = get_stt()
        tts = get_tts()
        return {
            "state": self._state.value,
            "listening": self._listening,
            "enabled": settings.voice_enabled,
            "wake_word": settings.wake_word,
            "last_transcript": self._last_transcript,
            "stt": {
                "provider": stt.name,
                "available": stt.available,
                "client_side": stt.client_side,
            },
            "tts": {"provider": tts.name, "available": tts.available},
            "audio": audio_manager.devices(),
        }

    async def set_state(self, state: VoiceState, message: str = "") -> None:
        self._state = state
        await bus.emit(
            Event.VOICE_STATE, message=message or state.value, state=state.value
        )

    def wire(self) -> None:
        """Mirror agent status changes into voice states."""
        if self._wired:
            return
        self._wired = True

        async def on_event(frame: dict[str, Any]) -> None:
            if self._state in {VoiceState.IDLE, VoiceState.LISTENING}:
                return

            kind = frame.get("type")
            payload = frame.get("payload", {}) or {}

            if kind == Event.STATUS_CHANGED.value:
                status = payload.get("status")
                mapped = _STATUS_TO_VOICE.get(status)
            elif str(kind).startswith("kernel_"):
                status = str(payload.get("state", ""))
                mapped = _KERNEL_STATE_TO_VOICE.get(status)
            else:
                return

            if mapped is not None and mapped is not self._state:
                self._state = mapped
                await bus.emit(Event.VOICE_STATE, message=str(status), state=mapped.value)

        bus.subscribe(on_event)

    # -- wake word ----------------------------------------------------------
    def strip_wake_word(self, text: str) -> tuple[str, bool]:
        """Remove a leading wake word. Returns (command, wake_word_present)."""
        wake = (settings.wake_word or "").strip().lower()
        if not wake:
            return text.strip(), False
        pattern = re.compile(rf"^\s*(?:hey\s+|ok\s+|hi\s+)?{re.escape(wake)}\b[\s,.:;!-]*", re.I)
        stripped = pattern.sub("", text, count=1)
        return stripped.strip(), stripped != text

    # -- speaking -------------------------------------------------------------
    async def speak(self, text: str) -> bool:
        clean = (text or "").strip()
        if not clean:
            return False
        previous = self._state
        await self.set_state(VoiceState.SPEAKING, clean[:120])
        await bus.emit(Event.SPEAKING, message=clean[:400])
        try:
            spoken = await get_tts().speak(clean)
        finally:
            if self._state is VoiceState.SPEAKING:
                self._state = previous if previous is not VoiceState.SPEAKING else VoiceState.IDLE
        return spoken

    # -- the main path --------------------------------------------------------
    async def handle_transcript(
        self, text: str, *, speak_reply: bool = True, require_wake_word: bool = False
    ) -> dict[str, Any]:
        """Run a recognised utterance through the agent and speak the answer."""
        raw = (text or "").strip()
        if not raw:
            return {"accepted": False, "reason": "empty transcript"}

        self._last_transcript = raw
        await bus.emit(Event.VOICE_TRANSCRIPT, message=raw, text=raw)
        audit.record(AuditEvent.VOICE_EVENT, message="transcript received", detail={"text": raw})

        command, had_wake = self.strip_wake_word(raw)
        if require_wake_word and not had_wake:
            await self.set_state(VoiceState.IDLE)
            return {"accepted": False, "reason": "wake word not detected", "transcript": raw}
        if not command:
            await self.speak("I heard my name but no command.")
            return {"accepted": False, "reason": "no command after wake word"}

        # "Stop" is an interrupt, not a task: it must work while something is
        # already running, which is exactly when the runtime refuses new work.
        # It is checked before the wake word is required, so the operator never
        # has to say a wake word to stop the machine.
        if is_stop_command(command) or is_stop_command(raw):
            from agent.emergency import emergency_stop

            result = await emergency_stop("voice interrupt")
            await self.set_state(VoiceState.IDLE, "stopped")
            if speak_reply:
                await self.speak("Stopped.")
            return {
                "accepted": True,
                "interrupted": True,
                "transcript": raw,
                "command": command,
                "stopped": result["detail"],
            }

        normalised = normalise(command)
        if normalised.corrections:
            log.info(
                "voice normalisation: %r -> %r %s",
                normalised.original, normalised.text, normalised.corrections,
            )
            audit.record(
                AuditEvent.VOICE_EVENT,
                message="transcript normalised",
                detail=normalised.to_dict(),
            )
        command = normalised.text or command

        # Phase 16: speech is elliptical. "Search for NVIDIA" after "Open
        # Chrome" is a complete request only in context, and "close it" with
        # nothing behind it is not a request at all -- so an unfillable
        # reference is asked about rather than guessed at.
        from perception.voice_context import context as conversational

        resolved = conversational.resolve(command)
        if not resolved.resolved:
            await self.set_state(VoiceState.IDLE, resolved.reason)
            if speak_reply:
                await self.speak(f"{resolved.reason}. What would you like me to do?")
            return {
                "accepted": False,
                "reason": resolved.reason,
                "transcript": raw,
                "command": command,
                "context": resolved.to_dict(),
            }
        if resolved.used_context:
            audit.record(
                AuditEvent.VOICE_EVENT,
                message="command resolved against the previous turn",
                detail=resolved.to_dict(),
            )
        command = resolved.text

        await self.set_state(VoiceState.THINKING, command)

        # Phase 15: speech goes through the kernel, exactly as text does. There
        # is no voice execution engine — the same policy gate, the same
        # permission prompt, the same verification and the same cancellation
        # apply, because it is literally the same pipeline.
        from kernel.core import kernel
        from kernel.models import ExecutionStatus

        try:
            result = await kernel.execute(
                command, source="voice", context_hint=resolved.hint
            )
        except RuntimeError as exc:
            await self.set_state(VoiceState.ERROR, str(exc))
            if speak_reply:
                await self.speak(str(exc))
            return {"accepted": False, "reason": str(exc)}

        succeeded = result.status in {
            ExecutionStatus.SUCCESS, ExecutionStatus.PARTIAL_SUCCESS
        }
        speech = self._speech_for(result, succeeded)

        await self.set_state(
            VoiceState.COMPLETED if succeeded else VoiceState.ERROR, speech
        )
        if speak_reply:
            await self.speak(speech)
        await self.set_state(VoiceState.IDLE)

        return {
            "accepted": True,
            "transcript": raw,
            "command": command,
            "task_id": result.execution_id,
            "execution_id": result.execution_id,
            "status": result.status.value,
            "verification": result.verification.value,
            "speech": speech,
            "detail": "; ".join(result.errors)[:300],
            "context": resolved.to_dict(),
        }

    @staticmethod
    def _speech_for(result: Any, succeeded: bool) -> str:
        """A short spoken reply. Says what happened, never how it was decided.

        Deliberately built from the result rather than asked of the model: this
        is the sentence the user hears about what just touched their computer,
        and it should be the record speaking, not a summary of it.
        """
        if succeeded:
            steps = len(result.steps)
            if result.verification.value == "PASS":
                return "Done."
            if result.verification.value in {"UNKNOWN", "TIMEOUT"}:
                return "Done, but I could not confirm it."
            return f"Finished {steps} step(s)."
        if result.status.value == "BLOCKED":
            return "I was not allowed to do that."
        if result.status.value == "CANCELLED":
            return "Stopped."
        if result.status.value == "TIMEOUT":
            return "That took too long, so I stopped."
        detail = "; ".join(result.errors)[:160]
        return f"That did not work. {detail}" if detail else "That did not work."

    # -- server-side listening loop --------------------------------------------
    async def listen_once(self, *, speak_reply: bool = True) -> dict[str, Any]:
        """Record from the mic, transcribe locally, and act on it."""
        stt = get_stt()
        if stt.client_side:
            return {
                "accepted": False,
                "reason": (
                    f"the '{stt.name}' provider recognises speech in the browser; "
                    "use the microphone button in the UI"
                ),
            }
        if not audio_manager.available:
            return {"accepted": False, "reason": "no microphone capture available"}

        await self.set_state(VoiceState.LISTENING, "listening")
        audio: Path | None = await audio_manager.record_until_silence()
        if audio is None:
            await self.set_state(VoiceState.IDLE)
            return {"accepted": False, "reason": "no speech detected"}

        await self.set_state(VoiceState.TRANSCRIBING, "transcribing")
        try:
            transcript: Transcript = await stt.transcribe(audio)
        except Exception as exc:  # noqa: BLE001
            await self.set_state(VoiceState.ERROR, str(exc))
            return {"accepted": False, "reason": f"transcription failed: {exc}"}
        finally:
            # Privacy: the recording exists only to be transcribed. Acting on a
            # misheard command is recoverable; a directory of the operator's
            # speech accumulating on disk is not.
            self._discard_recording(audio)

        if not transcript.text.strip():
            await self.set_state(VoiceState.IDLE)
            return {"accepted": False, "reason": "nothing was recognised"}

        # A low-confidence transcript is more dangerous than no transcript: it
        # looks like a command. Ask again rather than guess.
        if 0.0 < transcript.confidence < MIN_CONFIDENCE and not is_stop_command(transcript.text):
            await self.set_state(VoiceState.IDLE)
            if speak_reply:
                await self.speak("I didn't catch that. Please repeat.")
            return {
                "accepted": False,
                "reason": "low confidence",
                "confidence": transcript.confidence,
                "transcript": transcript.text,
            }

        return await self.handle_transcript(
            transcript.text, speak_reply=speak_reply, require_wake_word=self._listening
        )

    @staticmethod
    def _discard_recording(audio: Path | None) -> None:
        """Delete a recording once it has been transcribed (3.16)."""
        if audio is None:
            return
        try:
            audio.unlink(missing_ok=True)
        except OSError as exc:  # noqa: BLE001 - never fail a command over cleanup
            log.warning("could not delete recording %s: %s", audio, exc)

    async def start_listening(self) -> dict[str, Any]:
        """Continuous server-side listening (wake word required per utterance)."""
        stt = get_stt()
        if stt.client_side:
            self._listening = True
            await self.set_state(VoiceState.LISTENING, "browser microphone active")
            return {"listening": True, "mode": "client", "provider": stt.name}

        if self._loop_task is not None and not self._loop_task.done():
            return {"listening": True, "mode": "server", "already_running": True}

        self._listening = True
        self._loop_task = asyncio.create_task(self._listen_loop())
        return {"listening": True, "mode": "server", "provider": stt.name}

    async def _listen_loop(self) -> None:
        try:
            while self._listening:
                try:
                    await self.listen_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    log.warning("listen loop iteration failed: %s", exc)
                    await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            pass
        finally:
            self._listening = False
            await self.set_state(VoiceState.IDLE)

    async def stop_listening(self) -> dict[str, Any]:
        self._listening = False
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
        self._loop_task = None
        await self.set_state(VoiceState.IDLE, "stopped")
        return {"listening": False}


voice_agent = VoiceAgent()
