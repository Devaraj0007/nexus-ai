"""ML and DL model contracts (phase 11, steps 2 and 3).

No model is trained here and none is bundled. What is established is the shape
of the conversation between Nexus and a model, so that Phase 17 can drop in a
success predictor or a risk classifier without the executor learning anything
new.

The single most important rule, stated by the spec and enforced by the types:

    Do not fake predictions. If no trained model exists, return an explicit
    MODEL_NOT_AVAILABLE state. Never generate fake ML results.

So `Prediction` cannot be constructed as a successful result without a value
and a confidence, and `unavailable()` is the only way to produce the empty
case. There is deliberately no default that quietly means "0.5, probably fine".
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable

log = logging.getLogger("nexus.intelligence")


class ModelStatus(str, Enum):
    READY = "ready"
    #: The interface exists; no trained artefact is installed. The expected
    #: state for every model in phase 11.
    MODEL_NOT_AVAILABLE = "model_not_available"
    LOADING = "loading"
    ERROR = "error"


class ModelKind(str, Enum):
    ML = "ml"          # tabular / feature-based
    VISION = "vision"
    SPEECH = "speech"
    EMBEDDING = "embedding"
    MULTIMODAL = "multimodal"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class Prediction:
    """The envelope every model returns. Never fabricated."""

    model: str
    version: str
    status: ModelStatus
    prediction: dict[str, Any] = field(default_factory=dict)
    #: None when unknown. Never defaulted to a plausible number.
    confidence: float | None = None
    features: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    timestamp: str = field(default_factory=_now)

    @property
    def available(self) -> bool:
        return self.status is ModelStatus.READY

    @classmethod
    def unavailable(cls, model: str, version: str = "0", reason: str = "") -> "Prediction":
        """The honest empty result. The only way to say 'no model'."""
        return cls(
            model=model,
            version=version,
            status=ModelStatus.MODEL_NOT_AVAILABLE,
            reason=reason or "no trained model is installed for this task",
        )

    @classmethod
    def failed(cls, model: str, reason: str, version: str = "0") -> "Prediction":
        return cls(model=model, version=version, status=ModelStatus.ERROR, reason=reason[:300])

    @classmethod
    def of(
        cls,
        model: str,
        version: str,
        value: dict[str, Any],
        confidence: float,
        features: dict[str, Any] | None = None,
    ) -> "Prediction":
        """A real result. Requires both a value and a measured confidence."""
        if not value:
            raise ValueError("a READY prediction must carry a value")
        return cls(
            model=model,
            version=version,
            status=ModelStatus.READY,
            prediction=value,
            confidence=max(0.0, min(1.0, float(confidence))),
            features=features or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "version": self.version,
            "status": self.status.value,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "features": self.features,
            "reason": self.reason,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class FeatureSpec:
    """One input a model expects. The schema is declared, not inferred."""

    name: str
    dtype: str  # number | bool | category | text
    description: str = ""
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "description": self.description,
            "required": self.required,
        }


class NexusModel(ABC):
    """Common ground for every model Nexus can consult."""

    name: str = "abstract"
    version: str = "0"
    kind: ModelKind = ModelKind.ML
    description: str = ""

    @property
    def status(self) -> ModelStatus:
        """Default: the interface exists, the artefact does not."""
        return ModelStatus.MODEL_NOT_AVAILABLE

    @property
    def available(self) -> bool:
        return self.status is ModelStatus.READY

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "kind": self.kind.value,
            "description": self.description,
            "status": self.status.value,
        }


class MLModel(NexusModel):
    """Feature-in, prediction-out. Success prediction, risk scoring, ranking."""

    kind = ModelKind.ML
    features: tuple[FeatureSpec, ...] = ()

    def validate_features(self, values: dict[str, Any]) -> tuple[bool, str]:
        """Check inputs against the declared schema before predicting.

        A model asked to score a half-filled feature vector will answer, and the
        answer will be meaningless. Better to refuse and say which field is
        missing.
        """
        missing = [f.name for f in self.features if f.required and f.name not in values]
        if missing:
            return False, f"missing required feature(s): {', '.join(missing)}"
        return True, ""

    @abstractmethod
    async def predict(self, features: dict[str, Any]) -> Prediction: ...

    async def evaluate(self, samples: Iterable[dict[str, Any]]) -> Prediction:
        """Offline evaluation hook. Unavailable until a model exists."""
        return Prediction.unavailable(self.name, self.version, "evaluation needs a trained model")


class DLModel(NexusModel):
    """Deep models. Inference is expensive, so callers check `available` first."""

    @abstractmethod
    async def infer(self, payload: Any) -> Prediction: ...


class VisionModel(DLModel):
    kind = ModelKind.VISION


class SpeechModel(DLModel):
    kind = ModelKind.SPEECH


class EmbeddingModel(DLModel):
    kind = ModelKind.EMBEDDING

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class MultimodalModel(DLModel):
    kind = ModelKind.MULTIMODAL


class UntrainedModel(MLModel):
    """A named slot for a model Phase 17 will train.

    Registering these now is not a placeholder implementation — it is a
    declaration of the feature schema each future model needs, which is what
    makes `telemetry` able to collect the right data today. Asking one for a
    prediction always says MODEL_NOT_AVAILABLE.
    """

    def __init__(
        self,
        name: str,
        description: str,
        features: tuple[FeatureSpec, ...],
    ) -> None:
        self.name = name
        self.description = description
        self.features = features

    async def predict(self, features: dict[str, Any]) -> Prediction:
        return Prediction.unavailable(
            self.name, self.version, "declared for a future phase; not yet trained"
        )


class ModelRegistry:
    """Every model Nexus knows about, trained or not."""

    def __init__(self) -> None:
        self._models: dict[str, NexusModel] = {}

    def register(self, model: NexusModel) -> NexusModel:
        if model.name in self._models:
            raise RuntimeError(f"duplicate model registration: {model.name}")
        self._models[model.name] = model
        return model

    def replace(self, model: NexusModel) -> NexusModel:
        """Swap a registered model for another under the same name.

        This is how a phase-11 `UntrainedModel` slot becomes a phase-17 trained
        model: the name, and therefore every caller, stays the same. Refuses to
        introduce a name that was never declared, so a typo registers nothing
        rather than creating a second model nobody consults.
        """
        if model.name not in self._models:
            raise KeyError(f"no model named '{model.name}' is registered")
        self._models[model.name] = model
        return model

    def get(self, name: str) -> NexusModel | None:
        return self._models.get(name)

    def names(self) -> list[str]:
        return sorted(self._models)

    def catalogue(self) -> list[dict[str, Any]]:
        return [self._models[n].info() for n in self.names()]

    def available(self) -> list[str]:
        return [n for n, m in sorted(self._models.items()) if m.available]

    def __len__(self) -> int:
        return len(self._models)


registry = ModelRegistry()


# ---------------------------------------------------------------------------
# The models Phase 17 will train. Declared now so their feature schemas are
# fixed and `telemetry` collects exactly what they will need.
# ---------------------------------------------------------------------------

_TASK_FEATURES = (
    FeatureSpec("application", "category", "Foreground application at plan time"),
    FeatureSpec("strategy", "category", "Automation strategy identifier"),
    FeatureSpec("tool", "category", "Tool the step calls"),
    FeatureSpec("complexity", "category", "Reasoning tier assigned to the request"),
    FeatureSpec("step_count", "number", "Steps in the plan"),
    FeatureSpec("observation_source", "category", "Where the target came from"),
    FeatureSpec("target_confidence", "number", "Confidence in the resolved target", required=False),
    FeatureSpec("prior_success_rate", "number", "Historical success for this strategy", required=False),
)

registry.register(
    UntrainedModel(
        "task_success",
        "Predicts whether a planned task will succeed, before running it",
        _TASK_FEATURES,
    )
)
registry.register(
    UntrainedModel(
        "strategy_ranking",
        "Ranks candidate automation strategies for an application",
        _TASK_FEATURES,
    )
)
registry.register(
    UntrainedModel(
        "risk_classification",
        "Predicts the risk of an action from its parameters and context",
        (
            FeatureSpec("tool", "category", "Tool being called"),
            FeatureSpec("declared_risk", "number", "Risk floor declared by the tool"),
            FeatureSpec("touches_path", "bool", "Whether a filesystem path is involved"),
            FeatureSpec("is_destructive", "bool", "Whether the tool is marked destructive"),
        ),
    )
)
