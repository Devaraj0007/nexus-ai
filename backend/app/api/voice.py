"""Voice endpoints."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from app.config import settings
from voice.audio_manager import audio_manager
from voice.speech_to_text import get_stt
from voice.text_to_speech import get_tts
from voice.voice_agent import voice_agent

router = APIRouter(prefix="/api/voice", tags=["voice"])

MAX_UPLOAD_BYTES = 12 * 1024 * 1024


@router.get("/status")
async def voice_status() -> dict[str, Any]:
    return voice_agent.status


@router.post("/start")
async def start_listening() -> dict[str, Any]:
    if not settings.voice_enabled:
        raise HTTPException(status.HTTP_409_CONFLICT, "Voice is disabled in configuration")
    return await voice_agent.start_listening()


@router.post("/stop")
async def stop_listening() -> dict[str, Any]:
    return await voice_agent.stop_listening()


class TranscriptRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    speak_reply: bool = True
    require_wake_word: bool = False


@router.post("/transcript")
async def submit_transcript(payload: TranscriptRequest) -> dict[str, Any]:
    """Accept a transcript recognised by the client and act on it."""
    return await voice_agent.handle_transcript(
        payload.text,
        speak_reply=payload.speak_reply,
        require_wake_word=payload.require_wake_word,
    )


@router.post("/listen-once")
async def listen_once() -> dict[str, Any]:
    """Record one utterance server-side and act on it."""
    return await voice_agent.listen_once()


@router.post("/transcribe")
async def transcribe_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    """Transcribe an uploaded audio file with the server-side provider."""
    stt = get_stt()
    if stt.client_side:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"The '{stt.name}' provider does not transcribe server-side audio. "
            "Install faster-whisper or post the recognised text to /api/voice/transcript.",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Audio file is too large")

    # Never trust the client's filename: keep the extension, discard the path.
    suffix = Path(file.filename or "audio.wav").suffix.lower()
    if suffix not in {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"}:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"Unsupported audio type '{suffix}'")

    target = settings.data_dir / "audio"
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"upload-{uuid.uuid4().hex[:12]}{suffix}"
    path.write_bytes(data)

    transcript = await stt.transcribe(path)
    return transcript.to_dict()


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1200)


@router.post("/speak")
async def speak(payload: SpeakRequest) -> dict[str, Any]:
    spoken = await voice_agent.speak(payload.text)
    return {"spoken": spoken, "provider": get_tts().name}


@router.get("/devices")
async def devices() -> dict[str, Any]:
    return audio_manager.devices()


@router.get("/voices")
async def voices() -> dict[str, Any]:
    tts = get_tts()
    return {"provider": tts.name, "voices": tts.voices()}
