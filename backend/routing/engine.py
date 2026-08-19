"""The routing engine (phase 19, steps 19.1, 19.2, 19.6, 19.7, 19.9, 19.10).

    what capability?  which model?  where?  at what cost?  with what latency?
    under what privacy requirement?

One function answers all of that — `route` — and the order it works in is the
security property:

    1. HARD CONSTRAINTS   privacy, capability, trust, VRAM, health
    2. SCORING            latency, cost, privacy, quality, weighted by objective
    3. CONFIDENCE         and a deterministic fallback when it is too low
    4. FALLBACK CHAIN     ordered alternatives, each of which was also legal

Step 1 eliminates; step 2 only orders what survived. That is why an objective
can never route a screenshot off this machine: `LOW_LATENCY` reweights step 2,
and the screen's device-only classification was applied in step 1.

**Credentials never reach the routing logic.** The router works with provider
*names* and measured health. The only thing it asks about a provider's
credentials is `settings.ai_configured` -- a boolean saying whether one exists.
Nothing in a `RoutingDecision` can carry a secret because nothing in this
package ever holds one, and a test scans the source to keep it that way.

**A refusal is an outcome.** When no candidate survives the hard constraints,
the answer is `Destination.NONE` with the reason — not the least-bad remaining
option. Deterministic paths keep working; what stops is the inference that had
nowhere legal to run.
"""

from __future__ import annotations

import logging
from typing import Any

from intelligence.routing import DataClass
from routing.models import (
    OBJECTIVE_WEIGHTS,
    Candidate,
    Capability,
    CostClass,
    Destination,
    Objective,
    RoutingDecision,
    ScoredCandidate,
    TaskRequirements,
)

log = logging.getLogger("nexus.routing.engine")

#: Below this score margin between the top two, the choice is not meaningful
#: and the deterministic order is used instead.
MIN_MARGIN = 0.05

#: Below this confidence the router does not claim to have chosen; it falls
#: back to the deterministic local-first order and says so.
MIN_CONFIDENCE = 0.35

#: Latency, in milliseconds, that scores 0.0. Above this everything is slow.
LATENCY_CEILING_MS = 20_000

#: Deterministic preference order, used when scoring cannot distinguish. Local
#: first, remote second, another machine last — the same order phase 11's
#: local-first policy implies.
DETERMINISTIC_ORDER = (
    Destination.LOCAL_GPU,
    Destination.LOCAL_CPU,
    Destination.NVIDIA,
    Destination.REMOTE_DEVICE,
)

#: Quality tiers. Coarse and honest: a hosted 70B model is a bigger model than
#: local OpenCV, and that is all this claims.
_QUALITY = {
    Destination.LOCAL_CPU: 0.5,
    Destination.LOCAL_GPU: 0.6,
    Destination.NVIDIA: 0.9,
    Destination.REMOTE_DEVICE: 0.6,
}


def _local_candidates(
    requirements: TaskRequirements, health: Any
) -> tuple[list[Candidate], list[dict[str, str]]]:
    """This machine, as one or two candidates."""
    from routing.compute import can_run, local_model_available

    candidates: list[Candidate] = []
    rejected: list[dict[str, str]] = []

    available, why_not = local_model_available(requirements.capability.value)
    if not available:
        rejected.append({"destination": "local", "reason": why_not})
        return candidates, rejected

    compute = can_run(vram_mb=requirements.vram_mb, require_gpu=bool(requirements.vram_mb))
    destination = Destination.LOCAL_GPU if compute.on_gpu else Destination.LOCAL_CPU

    if requirements.vram_mb and not compute.fits:
        rejected.append({"destination": destination.value, "reason": compute.reason})
        return candidates, rejected

    candidates.append(
        Candidate(
            destination=destination,
            name="this machine",
            reference="local",
            available=True,
            latency_ms=health.local.latency_ms if health.local else None,
            # Local inference costs the operator nothing per call.
            cost=CostClass.FREE,
            reliability=health.local.reliability if health.local else None,
            quality=_QUALITY[destination],
            vram_available_mb=compute.snapshot.get("vram_free_mb"),
            detail=compute.reason,
        )
    )
    return candidates, rejected


def _provider_candidates(
    requirements: TaskRequirements, health: Any
) -> tuple[list[Candidate], list[dict[str, str]]]:
    """NVIDIA, through the existing provider abstraction."""
    from app.config import settings

    candidates: list[Candidate] = []
    rejected: list[dict[str, str]] = []

    provider = health.providers.get("nvidia")
    if provider is None or not provider.available:
        rejected.append(
            {
                "destination": Destination.NVIDIA.value,
                "reason": (provider.detail if provider else "not configured"),
            }
        )
        return candidates, rejected

    if not provider.healthy:
        rejected.append(
            {
                "destination": Destination.NVIDIA.value,
                "reason": f"unhealthy: error rate {provider.error_rate}",
            }
        )
        return candidates, rejected

    model = {
        Capability.VISION: settings.nvidia_vision_model,
        Capability.EMBEDDING: settings.nvidia_embed_model,
    }.get(requirements.capability, settings.nvidia_model)

    candidates.append(
        Candidate(
            destination=Destination.NVIDIA,
            name="NVIDIA",
            reference=model,
            available=True,
            latency_ms=provider.latency_ms,
            # Metered, not a number: Nexus does not know this account's price.
            cost=CostClass.METERED,
            reliability=provider.reliability,
            quality=_QUALITY[Destination.NVIDIA],
            detail=provider.detail,
        )
    )
    return candidates, rejected


def _device_candidates(
    requirements: TaskRequirements,
) -> tuple[list[Candidate], list[dict[str, str]]]:
    """Trusted machines that advertise what this needs."""
    from routing.devices import select

    capabilities: list[str] = []
    if requirements.capability is Capability.DESKTOP_ACTION:
        capabilities.append("desktop.control")
    if requirements.capability is Capability.VISION:
        capabilities.append("desktop.observe")

    routing = select(
        capabilities=capabilities,
        needs_gpu=bool(requirements.vram_mb),
        exclude=[],
    )
    candidates: list[Candidate] = []
    for choice in routing.candidates:
        candidates.append(
            Candidate(
                destination=Destination.REMOTE_DEVICE,
                name=choice.name,
                reference=choice.device_id,
                available=True,
                latency_ms=None,  # nothing has measured a round trip yet
                cost=CostClass.FREE,
                reliability=choice.axes.get("liveness"),
                quality=_QUALITY[Destination.REMOTE_DEVICE],
                detail=choice.reason,
            )
        )
    return candidates, list(routing.rejected)


def _score(
    candidate: Candidate, objective: Objective, requirements: TaskRequirements
) -> ScoredCandidate:
    """Weighted score over the four axes, renormalised over what was measured."""
    weights = OBJECTIVE_WEIGHTS[objective]
    axes: dict[str, float] = {}
    unmeasured: list[str] = []

    if candidate.latency_ms is None:
        unmeasured.append("latency")
    else:
        axes["latency"] = max(
            0.0, 1.0 - min(1.0, candidate.latency_ms / LATENCY_CEILING_MS)
        )

    if candidate.cost is CostClass.UNKNOWN:
        unmeasured.append("cost")
    else:
        axes["cost"] = 1.0 if candidate.cost is CostClass.FREE else 0.3

    # Privacy is a property of the route, and it is always knowable.
    axes["privacy"] = 0.2 if candidate.leaves_device else 1.0
    axes["quality"] = candidate.quality

    total = sum(weights[axis] * value for axis, value in axes.items())
    weight_sum = sum(weights[axis] for axis in axes)
    score = total / weight_sum if weight_sum else 0.0

    if candidate.reliability is not None:
        # Measured failure is a discount, never a bonus: a destination with no
        # measurement is not penalised, but one that fails half the time is.
        score *= max(0.3, candidate.reliability)

    if (
        requirements.latency_budget_ms
        and candidate.latency_ms is not None
        and candidate.latency_ms > requirements.latency_budget_ms
    ):
        score *= 0.5

    return ScoredCandidate(candidate=candidate, score=score, axes=axes, unmeasured=unmeasured)


def route(
    requirements: TaskRequirements | None = None,
    *,
    objective: Objective = Objective.BALANCED,
) -> RoutingDecision:
    """Decide where this work runs."""
    from routing.health import report

    requirements = requirements or TaskRequirements()
    decision = RoutingDecision(objective=objective, requirements=requirements.to_dict())
    health = report()

    # ---- 1. hard constraints -----------------------------------------
    pinned, pin_reason = requirements.device_only

    # PRIVACY_FIRST is not a heavier weight on the privacy axis -- it is a
    # constraint. An objective named "privacy first" that still routed off the
    # machine when the remote scored better would be a setting that does not
    # do what it says, which is worse than not offering it.
    if objective is Objective.PRIVACY_FIRST and not pinned:
        pinned = True
        pin_reason = "the PRIVACY_FIRST objective keeps this work on this machine"

    if pinned:
        decision.constraints.append(pin_reason)

    candidates: list[Candidate] = []
    local, rejected = _local_candidates(requirements, health)
    candidates.extend(local)
    decision.rejected.extend(rejected)

    if pinned:
        # Everything that leaves the device is eliminated here, before any
        # score is computed. No objective can reverse this.
        for destination in (Destination.NVIDIA, Destination.REMOTE_DEVICE):
            decision.rejected.append(
                {"destination": destination.value, "reason": pin_reason}
            )
    else:
        provider, provider_rejected = _provider_candidates(requirements, health)
        candidates.extend(provider)
        decision.rejected.extend(provider_rejected)

        devices, device_rejected = _device_candidates(requirements)
        candidates.extend(devices)
        decision.rejected.extend(
            {"destination": Destination.REMOTE_DEVICE.value, **r} for r in device_rejected
        )

    if requirements.target_device:
        # A named device is a constraint, not a hint.
        decision.constraints.append(f"the caller named device {requirements.target_device}")
        named = [
            c
            for c in candidates
            if c.destination is Destination.REMOTE_DEVICE
            and c.reference == requirements.target_device
        ]
        if not named:
            decision.refused = True
            decision.reason = (
                f"device '{requirements.target_device}' is not available for this task"
            )
            return decision
        candidates = named

    if not candidates:
        decision.refused = True
        decision.reason = (
            "no destination satisfies this task's constraints"
            + (f" ({pin_reason})" if pinned else "")
        )
        return decision

    # ---- 2. scoring ----------------------------------------------------
    scored = sorted(
        (_score(c, objective, requirements) for c in candidates),
        key=lambda s: s.score,
        reverse=True,
    )
    decision.considered = [s.to_dict() for s in scored]

    best = scored[0]
    runner_up = scored[1] if len(scored) > 1 else None

    # ---- 3. confidence and deterministic fallback ----------------------
    margin = (best.score - runner_up.score) if runner_up else best.score
    confidence = round(min(1.0, best.score * (0.5 + min(0.5, margin * 4))), 4)

    if len(scored) == 1:
        # Nothing to choose between. Say that, rather than reporting a
        # comparison that did not happen.
        decision.reason = (
            f"the only destination that satisfies this task's constraints"
            + (f"; {best.candidate.detail}" if best.candidate.detail else "")
        )
        confidence = round(min(confidence, MIN_CONFIDENCE), 4)
    elif confidence < MIN_CONFIDENCE or margin < MIN_MARGIN:
        ordered = sorted(
            scored,
            key=lambda s: DETERMINISTIC_ORDER.index(s.candidate.destination)
            if s.candidate.destination in DETERMINISTIC_ORDER
            else len(DETERMINISTIC_ORDER),
        )
        best = ordered[0]
        decision.reason = (
            "the candidates were too close to choose between "
            f"(margin {margin:.2f}); used the deterministic local-first order"
        )
        confidence = round(min(confidence, MIN_CONFIDENCE), 4)
    else:
        measured = [a for a in ("latency", "cost") if a not in best.unmeasured]
        decision.reason = (
            f"best {objective.value} score {best.score:.2f}"
            + (f", measured on {', '.join(measured)}" if measured else ", nothing measured yet")
            + (f"; {best.candidate.detail}" if best.candidate.detail else "")
        )

    chosen = best.candidate
    decision.destination = chosen.destination
    decision.provider = chosen.name
    decision.model = chosen.reference if chosen.destination is Destination.NVIDIA else ""
    decision.device = (
        chosen.reference if chosen.destination is Destination.REMOTE_DEVICE else "local"
    )
    decision.confidence = confidence

    # ---- 4. fallback chain ---------------------------------------------
    decision.fallback = [
        s.candidate.to_dict() for s in scored if s.candidate is not chosen
    ]
    return decision


def route_for(
    capability: Capability | str,
    *,
    objective: Objective = Objective.BALANCED,
    data_classes: list[DataClass] | None = None,
    privacy_sensitive: bool = False,
    vram_mb: int = 0,
    latency_budget_ms: int | None = None,
    target_device: str = "",
    description: str = "",
) -> RoutingDecision:
    """Convenience wrapper: route one capability with the usual constraints."""
    return route(
        TaskRequirements(
            capability=Capability(capability) if isinstance(capability, str) else capability,
            data_classes=data_classes or [DataClass.USER_REQUEST],
            privacy_sensitive=privacy_sensitive,
            vram_mb=vram_mb,
            latency_budget_ms=latency_budget_ms,
            target_device=target_device,
            description=description,
        ),
        objective=objective,
    )
