"""Features (phase 17, steps 17.2 to 17.4).

One vectoriser, fitted on the training set and persisted with the model. That
is the whole point of putting this in its own module: the commonest way a
deployed model quietly stops working is that inference builds its features
slightly differently from training, and the only defence is that both call the
same fitted object.

Design choices worth stating:

**Categories are one-hot against a fitted vocabulary, with an explicit
`__unseen__` slot.** An application or strategy the model never saw during
training is not silently dropped and not hashed into a random column — it lands
in a column that means "unfamiliar", which is a real signal, and one the ranker
uses to lower its confidence.

**Numerics are log-scaled and standardised** with the training set's own mean
and deviation. Step counts and action counts span one to dozens; without
scaling, the larger column dominates every gradient step.

**Only pre-execution signals are features.** The `_NUMERIC` list is two entries
long, and the comment above it explains why at length: everything else a
telemetry row carries is measured during or after the run, and a model fitted
on those predicts the past.

`transform_pair` is what makes ranking work: a candidate strategy is not a
label to predict, it is an *input* — the model scores (context, strategy)
pairs, so a new strategy can be ranked without retraining the output layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from learning.dataset import Dataset, TrainingExample

#: The slot every unseen category falls into.
UNSEEN = "__unseen__"

#: Categories seen fewer times than this are folded into UNSEEN at fit time,
#: so a one-off value cannot become its own coefficient.
MIN_CATEGORY_COUNT = 2

_CATEGORICAL = ("application", "intent", "environment", "device", "strategy")

#: **Only what is known before the task runs.** This list is short on purpose
#: and it is the most important line in the module.
#:
#: A telemetry row also carries `duration_ms`, `recovery_attempts`,
#: `failed_count` and `ai_calls`. Every one of them is measured *during or
#: after* execution, and every one of them is enormously predictive of the
#: outcome — because they are partly the outcome. A success model fitted on
#: them scores beautifully offline and is useless in production, where it is
#: asked before any of them exist. That is target leakage, and it is the
#: single easiest way to ship a model whose benchmark is a fiction.
#:
#: `step_count` and `action_count` come from the plan, which exists before
#: execution begins, so both are legitimately available at prediction time.
_NUMERIC = ("step_count", "action_count")

#: Numerics whose zero genuinely means "not measured" rather than "zero".
_MISSING_AWARE: frozenset[str] = frozenset()


@dataclass
class Vectoriser:
    """Fitted feature mapping. Persisted with the model that uses it."""

    vocabularies: dict[str, list[str]] = field(default_factory=dict)
    means: dict[str, float] = field(default_factory=dict)
    deviations: dict[str, float] = field(default_factory=dict)
    names: list[str] = field(default_factory=list)
    #: Whether the strategy is part of the vector (ranking) or not.
    include_strategy: bool = True

    # -- fitting --------------------------------------------------------
    @classmethod
    def fit(cls, dataset: Dataset, *, include_strategy: bool = True) -> "Vectoriser":
        vectoriser = cls(include_strategy=include_strategy)

        for field_name in _CATEGORICAL:
            if field_name == "strategy" and not include_strategy:
                continue
            counts: dict[str, int] = {}
            for example in dataset.examples:
                value = vectoriser._category(example, field_name)
                counts[value] = counts.get(value, 0) + 1
            vocabulary = sorted(v for v, n in counts.items() if n >= MIN_CATEGORY_COUNT)
            vectoriser.vocabularies[field_name] = [*vocabulary, UNSEEN]

        raw: dict[str, list[float]] = {name: [] for name in _NUMERIC}
        for example in dataset.examples:
            for name in _NUMERIC:
                raw[name].append(_scale(vectoriser._numeric(example, name)))
        for name, values in raw.items():
            mean = sum(values) / len(values) if values else 0.0
            variance = (
                sum((v - mean) ** 2 for v in values) / len(values) if values else 0.0
            )
            vectoriser.means[name] = mean
            # A constant column has zero variance; dividing by it would produce
            # NaNs that propagate silently through every weight.
            vectoriser.deviations[name] = math.sqrt(variance) or 1.0

        vectoriser.names = vectoriser._build_names()
        return vectoriser

    def _build_names(self) -> list[str]:
        names: list[str] = []
        for field_name in _CATEGORICAL:
            for value in self.vocabularies.get(field_name, []):
                names.append(f"{field_name}={value}")
        for name in _NUMERIC:
            names.append(name)
            if name in _MISSING_AWARE:
                names.append(f"{name}__missing")
        names.append("__bias")
        return names

    # -- extraction -----------------------------------------------------
    @staticmethod
    def _category(example: TrainingExample, field_name: str) -> str:
        value = getattr(example, field_name, "")
        return str(value or "unknown").strip().lower() or "unknown"

    @staticmethod
    def _numeric(example: TrainingExample, name: str) -> float:
        if name == "action_count":
            return float(len(example.actions))
        return float(getattr(example, name, 0) or 0)

    def transform(self, example: TrainingExample) -> list[float]:
        """One example to one vector, in the fitted column order."""
        vector: list[float] = []

        for field_name in _CATEGORICAL:
            vocabulary = self.vocabularies.get(field_name)
            if not vocabulary:
                continue
            value = self._category(example, field_name)
            if value not in vocabulary:
                value = UNSEEN
            vector.extend(1.0 if v == value else 0.0 for v in vocabulary)

        for name in _NUMERIC:
            raw = self._numeric(example, name)
            scaled = (_scale(raw) - self.means.get(name, 0.0)) / self.deviations.get(name, 1.0)
            vector.append(scaled)
            if name in _MISSING_AWARE:
                vector.append(1.0 if raw <= 0 else 0.0)

        vector.append(1.0)  # bias
        return vector

    def transform_pair(
        self, example: TrainingExample, strategy: str
    ) -> list[float]:
        """Score a context against a *candidate* strategy rather than its own.

        Ranking asks "how would this task go with that strategy", so the
        strategy has to be an input. Replacing it on a copy keeps every other
        feature identical, which is what makes the comparison between
        candidates a comparison of the strategy alone.
        """
        import dataclasses

        return self.transform(dataclasses.replace(example, strategy=strategy))

    def transform_all(self, dataset: Dataset) -> list[list[float]]:
        return [self.transform(example) for example in dataset.examples]

    @property
    def width(self) -> int:
        return len(self.names)

    def unfamiliar(self, example: TrainingExample) -> list[str]:
        """Which of this example's categories the model has never seen.

        Used by the ranker to lower its own confidence rather than to refuse:
        an unfamiliar application is exactly when a prediction is weakest, and
        saying so is more useful than pretending otherwise.
        """
        out: list[str] = []
        for field_name in _CATEGORICAL:
            vocabulary = self.vocabularies.get(field_name)
            if not vocabulary:
                continue
            if self._category(example, field_name) not in vocabulary:
                out.append(field_name)
        return out

    # -- persistence ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "vocabularies": self.vocabularies,
            "means": self.means,
            "deviations": self.deviations,
            "names": self.names,
            "include_strategy": self.include_strategy,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Vectoriser":
        return cls(
            vocabularies={k: list(v) for k, v in (payload.get("vocabularies") or {}).items()},
            means=dict(payload.get("means") or {}),
            deviations=dict(payload.get("deviations") or {}),
            names=list(payload.get("names") or []),
            include_strategy=bool(payload.get("include_strategy", True)),
        )


def _scale(value: float) -> float:
    """log1p, so a 40-second task and a 400-millisecond one are comparable."""
    return math.log1p(max(0.0, float(value)))
