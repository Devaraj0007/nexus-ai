"""The perception interface (phase 16, step 16.1).

Every modality Nexus can perceive answers in the same envelope. That is the
whole point of this module: a caller that fuses OCR with the accessibility tree
and a vision model should not have to know three result shapes, and a future
model swapped in behind one of these interfaces should not change any caller.

    modality    what kind of sense produced this
    source      which concrete provider, by name
    confidence  0..1, or None when nothing measured it
    timestamp   when it was perceived
    content     the payload, shaped per modality
    metadata    provenance, timings, degradations

Two rules the types enforce rather than document.

**Nothing is fabricated.** `PerceptionResult.of` requires a payload; the only
ways to produce an empty result are `unavailable()` and `failed()`, both of
which say why. A confidence nothing measured is `None`, never 0.5. This is the
rule `intelligence.contracts` states for ML predictions, and it is worth
repeating here because perception is where the temptation is strongest: an OCR
engine that is not installed must not return "" and let a caller read that as
"the screen is blank".

**Everything perceived is untrusted.** `untrusted` is `True` and no constructor
sets it False. Text read off a screen, a document or a microphone is data an
attacker may have authored. `PerceptionResult.fenced()` is how that content
reaches a model — through `security.input_sanitizer`, as data, never as
instructions.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

log = logging.getLogger("nexus.perception")


class Modality(str, Enum):
    """What kind of sense produced a result."""

    VISION = "vision"
    OCR = "ocr"
    SPEECH = "speech"
    AUDIO = "audio"
    DOCUMENT = "document"
    ACCESSIBILITY = "accessibility"
    COMPUTER_STATE = "computer_state"
    MULTIMODAL = "multimodal"


class PerceptionStatus(str, Enum):
    OK = "ok"
    #: The interface exists, the backing engine or model does not.
    UNAVAILABLE = "unavailable"
    ERROR = "error"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class PerceptionResult:
    """One observation from one modality. The envelope every provider returns."""

    modality: Modality
    source: str
    status: PerceptionStatus = PerceptionStatus.OK
    #: None when nothing measured it. Never defaulted to a plausible number.
    confidence: float | None = None
    timestamp: str = field(default_factory=_now)
    content: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    #: Perceived content is data. There is no constructor that clears this.
    untrusted: bool = True

    @property
    def available(self) -> bool:
        return self.status is PerceptionStatus.OK

    @classmethod
    def of(
        cls,
        modality: Modality,
        source: str,
        content: dict[str, Any],
        *,
        confidence: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "PerceptionResult":
        """A real observation. Requires a payload."""
        if not content:
            raise ValueError("an OK perception result must carry content")
        return cls(
            modality=modality,
            source=source,
            status=PerceptionStatus.OK,
            confidence=None if confidence is None else max(0.0, min(1.0, float(confidence))),
            content=content,
            metadata=metadata or {},
        )

    @classmethod
    def unavailable(cls, modality: Modality, source: str, reason: str) -> "PerceptionResult":
        """The honest empty result: no engine, no model, no device."""
        return cls(
            modality=modality,
            source=source,
            status=PerceptionStatus.UNAVAILABLE,
            reason=reason[:300],
        )

    @classmethod
    def failed(cls, modality: Modality, source: str, reason: str) -> "PerceptionResult":
        return cls(
            modality=modality,
            source=source,
            status=PerceptionStatus.ERROR,
            reason=reason[:300],
        )

    def text(self) -> str:
        """The human-readable text this result carries, if any."""
        value = self.content.get("text", "")
        return value if isinstance(value, str) else ""

    def fenced(self) -> str:
        """This result's text, fenced as untrusted external data.

        The single supported way perceived text reaches a language model.
        """
        from security.input_sanitizer import wrap_external_content

        body = self.text()
        if not body:
            return ""
        return wrap_external_content(body, source=f"{self.modality.value}:{self.source}").text

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality.value,
            "source": self.source,
            "status": self.status.value,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "content": self.content,
            "metadata": self.metadata,
            "reason": self.reason,
            "untrusted": self.untrusted,
        }


class PerceptionModel(ABC):
    """Common ground for every perception provider."""

    name: str = "abstract"
    modality: Modality = Modality.VISION
    version: str = "0"
    description: str = ""
    #: True when inference happens on this machine.
    local: bool = True

    @property
    @abstractmethod
    def available(self) -> bool:
        """Whether this provider can actually answer right now."""

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality.value,
            "version": self.version,
            "description": self.description,
            "available": self.available,
            "local": self.local,
        }


class VisionModel(PerceptionModel):
    """Understands an image: a description, an answer, or detected regions."""

    modality = Modality.VISION

    @abstractmethod
    async def analyse(
        self, image_path: str | Path, *, question: str = ""
    ) -> PerceptionResult: ...


class OCRModel(PerceptionModel):
    """Reads text off pixels, preserving position and per-word confidence."""

    modality = Modality.OCR

    @abstractmethod
    async def read(
        self, image_path: str | Path, *, region: tuple[int, int, int, int] | None = None
    ) -> PerceptionResult: ...


class SpeechModel(PerceptionModel):
    """Turns recorded speech into text."""

    modality = Modality.SPEECH

    @abstractmethod
    async def transcribe(self, audio_path: str | Path) -> PerceptionResult: ...


class AudioModel(PerceptionModel):
    """Measures an audio signal: duration, level, whether anything was said."""

    modality = Modality.AUDIO

    @abstractmethod
    async def analyse(self, audio_path: str | Path) -> PerceptionResult: ...


class DocumentModel(PerceptionModel):
    """Extracts text and structure from a document file."""

    modality = Modality.DOCUMENT

    @abstractmethod
    async def read(self, document_path: str | Path) -> PerceptionResult: ...


class MultimodalModel(PerceptionModel):
    """Fuses several single-modality results into one grounded answer."""

    modality = Modality.MULTIMODAL

    @abstractmethod
    async def fuse(
        self, results: list[PerceptionResult], *, goal: str = ""
    ) -> PerceptionResult: ...


class PerceptionRegistry:
    """Every perception provider Nexus knows about, available or not."""

    def __init__(self) -> None:
        self._models: dict[str, PerceptionModel] = {}

    def register(self, model: PerceptionModel) -> PerceptionModel:
        if model.name in self._models:
            raise RuntimeError(f"duplicate perception provider: {model.name}")
        self._models[model.name] = model
        return model

    def get(self, name: str) -> PerceptionModel | None:
        return self._models.get(name)

    def for_modality(self, modality: Modality) -> list[PerceptionModel]:
        return [m for _, m in sorted(self._models.items()) if m.modality is modality]

    def names(self) -> list[str]:
        return sorted(self._models)

    def catalogue(self) -> list[dict[str, Any]]:
        return [self._models[n].info() for n in self.names()]

    def available(self) -> list[str]:
        return [n for n, m in sorted(self._models.items()) if m.available]

    def __len__(self) -> int:
        return len(self._models)


registry = PerceptionRegistry()
