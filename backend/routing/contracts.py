"""What a routing question is, and what an answer looks like (phase 19).

Nexus can do a given piece of work in several places: a local model, a remote
provider, this machine's CPU or GPU, or another trusted computer. Routing is
the decision between them, and this module fixes the vocabulary so the decision
is auditable rather than a heuristic buried in a call site.

A `RouteRequest` states what the work *needs*: the capability, how sensitive its
data is, how fast it has to be, how good it has to be, and what resources it
takes. A `RouteDecision` states where it goes, how confident that is, what was
rejected and why, and — crucially — what happens if the chosen route fails.

Two design rules the types carry:

**Requirements are not preferences.** A privacy requirement is a constraint: no
objective, no cost saving and no latency budget can route sensitive data
somewhere it may not go. Objectives only order the candidates that are already
permitted.

**A decision always names its fallback.** A router that picks the best option
and leaves failure handling to the caller has moved the hard part elsewhere.
`RouteDecision.fallbacks` is the ordered remainder of the permitted candidates,
so the caller's recovery path is decided at the same moment and by the same
rules as the primary.

Nothing here holds a credential. Candidates carry provider *names*; the API
key stays in `ai.nvidia_client`, which is the only module that has ever had it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from intelligence.routing import DataClass


class Objective(str, Enum):
    """What the operator wants optimised, when several routes are permitted."""

    LOW_LATENCY = "low_latency"
    LOW_COST = "low_cost"
    PRIVACY_FIRST = "privacy_first"
    QUALITY_FIRST = "quality_first"
    BALANCED = "balanced"


class Destination(str, Enum):
    """The kinds of place work can go."""

    LOCAL_CPU = "local_cpu"
    LOCAL_GPU = "local_gpu"
    LOCAL_MODEL = "local_model"
    NVIDIA = "nvidia"
    REMOTE_DEVICE = "remote_device"
    NONE = "none"


class Capability(str, Enum):
    """What kind of work is being routed."""

    PLANNING = "planning"          # language model reasoning
    VISION = "vision"              # image understanding
    OCR = "ocr"
    SPEECH = "speech"
    EMBEDDING = "embedding"
    DESKTOP_ACTION = "desktop_action"   # touching a machine's UI
    COMPUTE = "compute"            # general local compute


#: Which data class each capability carries by default. Overridable per
#: request, but never *downgraded* below the default: a caller cannot declare
#: screen pixels to be public content.
DEFAULT_DATA_CLASS: dict[Capability, DataClass] = {
    Capability.PLANNING: DataClass.USER_REQUEST,
    Capability.VISION: DataClass.SCREEN,
    Capability.OCR: DataClass.SCREEN,
    Capability.SPEECH: DataClass.INPUT,
    Capability.EMBEDDING: DataClass.APPLICATION_STATE,
    #: An action *request* — a capability name and its parameters — not a
    #: recording of the operator's keystrokes. Dispatching one to a trusted
    #: computer is what phase 14 exists to do, and it is gated there by device
    #: trust, advertised capability and the target's own policy. Classing it
    #: as `INPUT` would make the local-first rule forbid the entire distributed
    #: feature, which is not what that rule is for: `INPUT` protects captured
    #: keystrokes and microphone audio from being shipped to an inference
    #: provider.
    Capability.DESKTOP_ACTION: DataClass.APPLICATION_STATE,
    Capability.COMPUTE: DataClass.APPLICATION_STATE,
}


@dataclass
class ResourceNeed:
    """What the work costs to run somewhere."""

    vram_mb: int = 0
    memory_gb: float = 0.0
    #: True when the work genuinely needs a GPU rather than merely liking one.
    requires_gpu: bool = False
    estimated_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "vram_mb": self.vram_mb,
            "memory_gb": self.memory_gb,
            "requires_gpu": self.requires_gpu,
            "estimated_ms": self.estimated_ms,
        }


@dataclass
class RouteRequest:
    """One routing question."""

    capability: Capability
    objective: Objective = Objective.BALANCED
    #: Overrides the capability default. Only ever *more* restrictive.
    data_class: DataClass | None = None
    resources: ResourceNeed = field(default_factory=ResourceNeed)
    #: Milliseconds. 0 means "no stated budget".
    latency_budget_ms: int = 0
    #: The application or device this work concerns, for context.
    application: str = ""
    #: A specific device the caller wants, if any. Still fully evaluated.
    target_device: str = ""
    #: The tool or skill being routed, when there is one.
    capability_id: str = ""
    description: str = ""

    @property
    def effective_data_class(self) -> DataClass:
        default = DEFAULT_DATA_CLASS[self.capability]
        if self.data_class is None:
            return default
        # A caller may tighten the classification, never loosen it: the
        # capability's own default is the floor.
        from intelligence.routing import DEVICE_ONLY

        if default in DEVICE_ONLY and self.data_class not in DEVICE_ONLY:
            return default
        return self.data_class

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability.value,
            "objective": self.objective.value,
            "data_class": self.effective_data_class.value,
            "resources": self.resources.to_dict(),
            "latency_budget_ms": self.latency_budget_ms,
            "application": self.application,
            "target_device": self.target_device,
            "capability_id": self.capability_id,
            "description": self.description[:200],
        }


@dataclass
class Candidate:
    """One place the work could go, and what is known about it."""

    destination: Destination
    #: Provider, device or model name. Never a credential.
    name: str = ""
    device_id: str = ""
    model: str = ""
    available: bool = True
    #: Measured, not assumed. None when nothing has measured it.
    latency_ms: int | None = None
    #: Marginal cost per call in the operator's configured unit. 0.0 for local
    #: work; None when a remote provider's price is not configured.
    cost: float | None = None
    #: 0..1 health, from observed error rates and availability.
    health: float = 1.0
    #: Quality tier, from what the destination actually is. Not a benchmark.
    quality: float = 0.5
    #: Why this candidate is unusable, when it is.
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination": self.destination.value,
            "name": self.name,
            "device_id": self.device_id,
            "model": self.model,
            "available": self.available,
            "latency_ms": self.latency_ms,
            "cost": self.cost,
            "health": round(self.health, 3),
            "quality": round(self.quality, 3),
            "reason": self.reason,
            "metadata": self.metadata,
        }


@dataclass
class RouteDecision:
    """Where the work goes, why, and what happens if that fails."""

    request: RouteRequest
    destination: Destination = Destination.NONE
    selected: Candidate | None = None
    #: 0..1. Low confidence means the deterministic fallback is used instead.
    confidence: float = 0.0
    #: The permitted candidates that were not chosen, in order.
    fallbacks: list[Candidate] = field(default_factory=list)
    #: Candidates ruled out, each with the reason.
    rejected: list[Candidate] = field(default_factory=list)
    #: A short, safe explanation. Never a chain of thought.
    reason: str = ""
    #: The policy constraints that applied, named.
    constraints: list[str] = field(default_factory=list)
    #: True when the router could not decide and a deterministic rule was used.
    deterministic: bool = False
    #: True when the caller should ask the operator instead of proceeding.
    needs_user_input: bool = False

    @property
    def routable(self) -> bool:
        return self.destination is not Destination.NONE and self.selected is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request": self.request.to_dict(),
            "destination": self.destination.value,
            "selected": self.selected.to_dict() if self.selected else None,
            "confidence": round(self.confidence, 3),
            "fallbacks": [c.to_dict() for c in self.fallbacks],
            "rejected": [c.to_dict() for c in self.rejected],
            "reason": self.reason,
            "constraints": self.constraints,
            "deterministic": self.deterministic,
            "needs_user_input": self.needs_user_input,
            "routable": self.routable,
        }

    def explain(self) -> str:
        """One sentence a person can read. No internal reasoning."""
        if not self.routable:
            return f"No route available: {self.reason}"
        where = self.selected.name or self.destination.value
        return f"{where} — {self.reason}"
