"""The strategy learning loop (phase 17, steps 17.5 and 17.9).

    TASK -> CONTEXT -> CANDIDATE STRATEGIES -> ML RANKING -> POLICY
         -> EXECUTION -> VERIFICATION -> OUTCOME -> TRAINING DATA
         -> MODEL UPDATE

Most of that loop already existed. The kernel builds the context, resolves
capabilities, gates on policy, executes, verifies, and writes a telemetry row;
`learning.dataset` turns those rows into examples and `learning.training` fits
models from them. What this module adds is the one arrow that was missing —
ranking — and the constraints around it.

**The advice is advisory.** `advise` returns an ordering and a confidence. It
does not return permissions, it cannot mark a step safe, it does not touch the
policy engine, and nothing downstream treats a high score as authorisation. The
strategies it ranks are strategies the system already knows how to run; ML
chooses *between* things that are each independently gated, which is why a
compromised or simply wrong model can make Nexus slower or clumsier but cannot
make it do something it was not allowed to do.

**Degradation is explicit.** With no trained model the loop falls back to
measured history, and with no history it returns `NONE` — never an invented
ordering. The `source` field always says which of the three answered.

**Updating is a decision, not a drift.** `update` trains *candidates*. It never
activates anything: the loop cannot modify the model it is running on. That is
the "no uncontrolled online self-modification" rule, enforced by there being no
code path from an outcome to an activation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

log = logging.getLogger("nexus.learning.loop")

#: Below this the ML ordering is not used. A model that is barely better than
#: guessing should not be reordering anything.
MIN_ADVICE_CONFIDENCE = 0.15


class AdviceSource(str, Enum):
    ML = "ml"
    #: Measured per-application history, no model involved.
    HISTORY = "history"
    NONE = "none"


@dataclass
class RankedStrategy:
    strategy: str
    score: float
    #: Where the number came from: a fitted model, or an observed rate.
    basis: str = ""
    attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "score": round(self.score, 4),
            "basis": self.basis,
            "attempts": self.attempts,
        }


@dataclass
class StrategyAdvice:
    """An ordering, its provenance, and what it explicitly is not."""

    source: AdviceSource = AdviceSource.NONE
    strategies: list[RankedStrategy] = field(default_factory=list)
    confidence: float | None = None
    reason: str = ""
    application: str = ""
    model_id: str = ""
    #: Stated in the payload so no consumer has to infer it.
    advisory: bool = True

    @property
    def best(self) -> str:
        return self.strategies[0].strategy if self.strategies else ""

    @property
    def usable(self) -> bool:
        return bool(self.strategies) and self.source is not AdviceSource.NONE

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source.value,
            "best": self.best,
            "strategies": [s.to_dict() for s in self.strategies],
            "confidence": self.confidence,
            "reason": self.reason,
            "application": self.application,
            "model_id": self.model_id,
            # Load-bearing: this ordering grants nothing. Policy, permission
            # and verification are unchanged by anything in this payload.
            "advisory": True,
            "grants_permissions": False,
        }


async def advise(
    *,
    task: str = "",
    application: str = "",
    candidates: list[str] | None = None,
    intent: str = "",
    environment: str = "agent",
    device: str = "local",
    actions: list[str] | None = None,
    step_count: int = 0,
    allow_history: bool = True,
) -> StrategyAdvice:
    """Rank the candidate strategies for this task, or say why it cannot.

    Tries the trained ranker, then measured history, then gives up honestly.

    `allow_history=False` skips the fallback, which reads and aggregates the
    whole dataset. Callers on a latency path -- the kernel consults this on
    every execution -- pass False and accept `NONE` rather than paying for a
    full corpus scan to order two strategies.
    """
    from learning.models import ranking_model

    advice = StrategyAdvice(application=application or "unknown")

    features: dict[str, Any] = {
        "task": task,
        "application": application or "unknown",
        "intent": intent,
        "environment": environment,
        "device": device,
        "actions": actions or [],
        "step_count": step_count,
    }
    if candidates:
        features["candidates"] = candidates

    prediction = await ranking_model.predict(features)
    if prediction.available:
        confidence = prediction.confidence or 0.0
        ranked = [
            RankedStrategy(
                strategy=str(entry["strategy"]),
                score=float(entry["score"]),
                basis="model",
            )
            for entry in prediction.prediction.get("ranked", [])
        ]
        if ranked and confidence >= MIN_ADVICE_CONFIDENCE:
            advice.source = AdviceSource.ML
            advice.strategies = ranked
            advice.confidence = confidence
            advice.model_id = str(prediction.prediction.get("model_id", ""))
            unfamiliar = prediction.prediction.get("unfamiliar") or []
            advice.reason = (
                f"ranked by the trained model (confidence {confidence:.2f})"
                + (f"; unfamiliar context: {', '.join(unfamiliar)}" if unfamiliar else "")
            )
            return advice
        if ranked:
            advice.reason = (
                f"the model's confidence ({confidence:.2f}) is below "
                f"{MIN_ADVICE_CONFIDENCE}; falling back to measured history"
            )
    else:
        advice.reason = prediction.reason or "no ranking model is available"

    # -- fallback: what actually happened, per application ---------------
    if not allow_history:
        advice.source = AdviceSource.NONE
        advice.confidence = None
        advice.reason = (
            f"{advice.reason + '; ' if advice.reason else ''}"
            "measured history was not consulted on this path"
        )
        return advice

    history = _from_history(application or "unknown", candidates)
    if history:
        advice.source = AdviceSource.HISTORY
        advice.strategies = history
        # Not a model confidence. Evidence weight: how much has been observed.
        observed = sum(s.attempts for s in history)
        advice.confidence = round(min(1.0, observed / 50.0), 4)
        advice.reason = (
            f"{advice.reason + '; ' if advice.reason else ''}"
            f"ordered by measured success across {observed} recorded attempt(s)"
        )
        return advice

    advice.source = AdviceSource.NONE
    advice.confidence = None
    advice.reason = (
        f"{advice.reason + '; ' if advice.reason else ''}"
        f"nothing has been measured for '{application or 'this application'}' either"
    )
    return advice


def _from_history(
    application: str, candidates: list[str] | None
) -> list[RankedStrategy]:
    """Measured success rates, above the sample floor. Never a guess."""
    from learning.applications import measure

    try:
        learned = measure()
    except Exception as exc:  # noqa: BLE001 - advice must never fail a task
        log.debug("could not measure application history: %s", exc)
        return []

    entry = learned.get(application)
    if entry is None:
        return []

    ranked = [
        RankedStrategy(
            strategy=stats.strategy,
            score=float(stats.success_rate or 0.0),
            basis="measured_success_rate",
            attempts=stats.attempts,
        )
        for stats in entry.ranked()
    ]
    if candidates:
        allowed = set(candidates)
        ranked = [r for r in ranked if r.strategy in allowed]
    return ranked


def update() -> dict[str, Any]:
    """Retrain from the accumulated outcomes. Produces candidates only.

    There is deliberately no `activate=True` here. An execution's outcome can
    cause a model to be *trained*; only a person can cause one to be deployed.
    """
    from learning.training import train_all

    reports = [report.to_dict() for report in train_all()]
    return {
        "trained": reports,
        "activated": [],
        "note": (
            "training produces candidates; activation is a separate, explicit "
            "action and requires the validation gate to pass"
        ),
    }
