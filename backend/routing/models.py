"""Routing vocabulary (phase 19, steps 19.1, 19.5, 19.6 and 19.7).

What a task needs, where it could run, what was chosen, and — the part that
matters most — what was *not* chosen and why.

Three ideas the types are built around.

**A requirement is a constraint, not a preference.** `TaskRequirements` carries
hard constraints (the capability, the data classes involved, whether the work
is privacy-sensitive, how much VRAM a model needs) separately from soft ones (a
latency budget, a quality preference). Hard constraints eliminate candidates;
soft ones only order them. Mixing the two is how a router ends up sending a
screenshot to a remote provider because the remote was faster.

**Cost is a class, not a number.** Nexus does not know what an NVIDIA call
costs — that depends on the account, the model and the plan — so it does not
invent a figure. `CostClass` says FREE (this machine's own electricity),
METERED (a paid remote call) or UNKNOWN, and the objective ranks on that. An
invented price would be the exact kind of fabricated benchmark this project
refuses.

**Every decision carries its rejections.** `RoutingDecision.rejected` lists
each candidate that was considered and the reason it lost, and `explanation()`
renders a short, safe sentence for the UI. It is a summary of constraints and
measurements — never a model's reasoning, which the kernel already refuses to
propagate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from intelligence.routing import DataClass


class Objective(str, Enum):
    """What the operator is optimising for. Configurable per request."""

    LOW_LATENCY = "low_latency"
    LOW_COST = "low_cost"
    PRIVACY_FIRST = "privacy_first"
    QUALITY_FIRST = "quality_first"
    BALANCED = "balanced"


class Destination(str, Enum):
    """Where work can be sent."""

    LOCAL_CPU = "local_cpu"
    LOCAL_GPU = "local_gpu"
    NVIDIA = "nvidia"
    REMOTE_DEVICE = "remote_device"
    NONE = "none"

    @property
    def is_local(self) -> bool:
        return self in {Destination.LOCAL_CPU, Destination.LOCAL_GPU}

    @property
    def leaves_device(self) -> bool:
        return self in {Destination.NVIDIA, Destination.REMOTE_DEVICE}


class CostClass(str, Enum):
    FREE = "free"          # this machine's own resources
    METERED = "metered"    # a paid remote call
    UNKNOWN = "unknown"    # not measurable from here


class Capability(str, Enum):
    """What kind of work is being routed."""

    REASONING = "reasoning"
    VISION = "vision"
    OCR = "ocr"
    SPEECH = "speech"
    EMBEDDING = "embedding"
    DESKTOP_ACTION = "desktop_action"
    COMPUTE = "compute"


#: How each objective weights the four scored axes. They sum to 1.0 per row so
#: scores are comparable between objectives.
OBJECTIVE_WEIGHTS: dict[Objective, dict[str, float]] = {
    Objective.LOW_LATENCY: {"latency": 0.60, "cost": 0.10, "privacy": 0.15, "quality": 0.15},
    Objective.LOW_COST: {"latency": 0.15, "cost": 0.60, "privacy": 0.15, "quality": 0.10},
    Objective.PRIVACY_FIRST: {"latency": 0.10, "cost": 0.10, "privacy": 0.70, "quality": 0.10},
    Objective.QUALITY_FIRST: {"latency": 0.15, "cost": 0.10, "privacy": 0.15, "quality": 0.60},
    Objective.BALANCED: {"latency": 0.25, "cost": 0.25, "privacy": 0.25, "quality": 0.25},
}


@dataclass
class TaskRequirements:
    """What this piece of work needs. Hard constraints first."""

    capability: Capability = Capability.REASONING
    #: Classes of data the work carries. Drives the local-first decision.
    data_classes: list[DataClass] = field(default_factory=lambda: [DataClass.USER_REQUEST])
    #: Explicitly privacy-sensitive, beyond what the data classes imply.
    privacy_sensitive: bool = False
    #: VRAM a local model would need, in MB. 0 when no local model is involved.
    vram_mb: int = 0
    #: Soft: the latency the caller would like, in milliseconds. None = no budget.
    latency_budget_ms: int | None = None
    #: Soft: whether this task benefits from a larger model.
    quality_critical: bool = False
    #: Device the caller already named, if any.
    target_device: str = ""
    description: str = ""

    @property
    def device_only(self) -> tuple[bool, str]:
        """Whether the local-first policy pins this work to this machine."""
        from intelligence.routing import may_leave_device

        for data_class in self.data_classes:
            allowed, reason = may_leave_device(data_class)
            if not allowed:
                return True, reason
        if self.privacy_sensitive:
            return True, "the caller marked this work privacy-sensitive"
        return False, ""

    def to_dict(self) -> dict[str, Any]:
        pinned, reason = self.device_only
        return {
            "capability": self.capability.value,
            "data_classes": [d.value for d in self.data_classes],
            "privacy_sensitive": self.privacy_sensitive,
            "vram_mb": self.vram_mb,
            "latency_budget_ms": self.latency_budget_ms,
            "quality_critical": self.quality_critical,
            "target_device": self.target_device,
            "description": self.description,
            "device_only": pinned,
            "device_only_reason": reason,
        }


@dataclass
class Candidate:
    """One place the work could go, with what is known about it."""

    destination: Destination
    name: str = ""
    #: Device id for REMOTE_DEVICE; model name for a provider.
    reference: str = ""
    available: bool = True
    #: Measured, in milliseconds. None when nothing has been measured.
    latency_ms: int | None = None
    cost: CostClass = CostClass.UNKNOWN
    #: 0..1, from health: the inverse of the measured error rate.
    reliability: float | None = None
    #: Coarse capability tier. Larger remote models score higher on quality.
    quality: float = 0.5
    vram_available_mb: int | None = None
    detail: str = ""

    @property
    def leaves_device(self) -> bool:
        return self.destination.leaves_device

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination": self.destination.value,
            "name": self.name or self.destination.value,
            "reference": self.reference,
            "available": self.available,
            "latency_ms": self.latency_ms,
            "cost": self.cost.value,
            "reliability": self.reliability,
            "quality": self.quality,
            "vram_available_mb": self.vram_available_mb,
            "detail": self.detail,
        }


@dataclass
class ScoredCandidate:
    candidate: Candidate
    score: float = 0.0
    #: Axis -> the 0..1 value that went into the weighted sum.
    axes: dict[str, float] = field(default_factory=dict)
    #: Axes that could not be measured and were therefore not scored.
    unmeasured: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.candidate.to_dict(),
            "score": round(self.score, 4),
            "axes": {k: round(v, 4) for k, v in self.axes.items()},
            "unmeasured": self.unmeasured,
        }


@dataclass
class RoutingDecision:
    """Where the work goes, why, and what happens if that fails."""

    destination: Destination = Destination.NONE
    provider: str = ""
    device: str = ""
    model: str = ""
    objective: Objective = Objective.BALANCED
    #: 0..1. Low confidence means the deterministic fallback was used.
    confidence: float = 0.0
    reason: str = ""
    #: Ordered alternatives, best first, to try if the selection fails.
    fallback: list[dict[str, Any]] = field(default_factory=list)
    #: Every candidate that lost, and why.
    rejected: list[dict[str, str]] = field(default_factory=list)
    #: Hard constraints that shaped the outcome.
    constraints: list[str] = field(default_factory=list)
    considered: list[dict[str, Any]] = field(default_factory=list)
    requirements: dict[str, Any] = field(default_factory=dict)
    #: True when no candidate survived and the answer is "not here, not now".
    refused: bool = False

    @property
    def routed(self) -> bool:
        return self.destination is not Destination.NONE and not self.refused

    def explanation(self) -> str:
        """A short, safe sentence for the UI. Constraints and measurements only."""
        if not self.routed:
            return f"No route: {self.reason}"
        parts = [f"{self.destination.value}"]
        if self.device:
            parts.append(f"device {self.device}")
        if self.model:
            parts.append(f"model {self.model}")
        return f"{' / '.join(parts)} — {self.reason}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination": self.destination.value,
            "provider": self.provider,
            "device": self.device,
            "model": self.model,
            "objective": self.objective.value,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "explanation": self.explanation(),
            "fallback": self.fallback,
            "rejected": self.rejected,
            "constraints": self.constraints,
            "considered": self.considered,
            "requirements": self.requirements,
            "routed": self.routed,
            "refused": self.refused,
        }
