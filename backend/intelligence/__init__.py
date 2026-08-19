"""Nexus intelligence contracts (phase 11).

This package holds *interfaces and data structures*, not intelligence. That is
deliberate. Phase 11's job is to make the automation engine model-agnostic so
that later phases can add real ML and DL without touching the executor, the
policy engine or the tool registry.

What lives here:

``contracts``
    The ML and DL model interfaces, the prediction envelope, and the registry.
``confidence``
    One vocabulary for how sure Nexus is, including an explicit UNKNOWN.
``profiles``
    Per-application automation knowledge, and the strategy identifiers that
    later phases will rank.
``telemetry``
    The task-outcome dataset a future learning engine trains on.

What deliberately does **not** live here: anything that touches the machine.
The AI provider abstraction already exists in `ai.nvidia_client` and is not
duplicated; perception already exists in `automation.screen` and `vision`; the
world model already exists in `agent.world_state`. Phase 11 connects those,
it does not rebuild them.

The rule this package is written against, from the spec: **never generate fake
ML results.** With no trained model, every prediction path returns
`MODEL_NOT_AVAILABLE`, and every confidence with no measurement behind it is
`UNKNOWN`. A plausible-looking number invented to fill a field is worse than an
empty one, because it will be trusted.
"""

from __future__ import annotations

from intelligence.confidence import Confidence, ConfidenceReport, UNKNOWN
from intelligence.contracts import (
    DLModel,
    EmbeddingModel,
    MLModel,
    ModelRegistry,
    ModelStatus,
    Prediction,
    SpeechModel,
    VisionModel,
    registry,
)
from intelligence.profiles import (
    ApplicationProfile,
    ObservationSource,
    StrategyRecord,
    profiles,
    strategy_id,
)
from intelligence.telemetry import TaskOutcome, learning_log

__all__ = [
    "Confidence",
    "ConfidenceReport",
    "UNKNOWN",
    "MLModel",
    "DLModel",
    "VisionModel",
    "SpeechModel",
    "EmbeddingModel",
    "ModelRegistry",
    "ModelStatus",
    "Prediction",
    "registry",
    "ApplicationProfile",
    "ObservationSource",
    "StrategyRecord",
    "profiles",
    "strategy_id",
    "TaskOutcome",
    "learning_log",
]
