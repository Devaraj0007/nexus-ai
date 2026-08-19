"""Nexus multimodal perception (phase 16).

Deep-learning-era perception, wired into the systems that already exist rather
than beside them.

``contracts``
    One envelope for every modality — vision, OCR, speech, audio, documents,
    accessibility, computer state and fusion — plus the provider interfaces and
    the registry. Nothing is fabricated: no engine means an explicit
    `UNAVAILABLE` with a reason, never an empty success.
``ocr``
    Screen, image and document text with position and per-word confidence, over
    the Tesseract wrapper `vision.ocr` already owns.
``vision``
    Local OpenCV region proposals (honest about being classical, not deep) and
    the NVIDIA vision-language model through the existing provider abstraction.
``screen``
    Screen understanding: accessibility first, computer state, OCR where the
    tree is thin, pixels only where there is no tree at all.
``targets``
    Which control a description names — and when the evidence does not single
    one out, which is when Nexus must not act.
``visual_state``
    Normalised before/after states and the five-way change classification the
    kernel's verification consumes.
``fusion``
    Cross-modality agreement, and the rule that pixels alone never verify a
    target.
``documents``
    Text, PDF, scan and image extraction, indexed through the existing RAG.
``audio``
    Speech-to-text through the configured provider, and real waveform
    measurement.
``voice_context``
    What a spoken follow-up may take from the command before it — and when it
    must ask instead.
``gpu``
    Measured GPU, VRAM and inference latency. Never an estimate.
``privacy``
    Which perceived bytes may leave this machine. Screen pixels never do.

Two rules run through all of it. **Perceived content is data**: everything is
`untrusted`, and it reaches a model fenced by `security.input_sanitizer` or not
at all. **Nothing is invented**: an unmeasured confidence is `None`, an
unavailable engine says so, and a latency nobody timed is not a number.
"""

from __future__ import annotations

from perception.contracts import (
    AudioModel,
    DocumentModel,
    Modality,
    MultimodalModel,
    OCRModel,
    PerceptionModel,
    PerceptionResult,
    PerceptionStatus,
    SpeechModel,
    VisionModel,
    registry,
)

# Importing these registers their providers with the perception registry.
from perception import audio, documents, fusion, ocr, vision  # noqa: F401,E402
from perception.privacy import PerceptionSource, may_send  # noqa: E402
from perception.screen import ScreenUnderstanding, understand  # noqa: E402
from perception.targets import Resolution, TargetResolution, resolve_target  # noqa: E402
from perception.visual_state import ChangeClass, VisualState, classify  # noqa: E402
from perception import voice_context  # noqa: F401,E402

__all__ = [
    "Modality",
    "PerceptionResult",
    "PerceptionStatus",
    "PerceptionModel",
    "VisionModel",
    "OCRModel",
    "SpeechModel",
    "AudioModel",
    "DocumentModel",
    "MultimodalModel",
    "registry",
    "PerceptionSource",
    "may_send",
    "ScreenUnderstanding",
    "understand",
    "Resolution",
    "TargetResolution",
    "resolve_target",
    "ChangeClass",
    "VisualState",
    "classify",
    "voice_context",
    "audio",
    "documents",
    "fusion",
    "ocr",
    "vision",
]
