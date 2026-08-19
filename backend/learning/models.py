"""The trained models (phase 17, steps 17.2, 17.3 and 17.4).

Three models, filling the three slots phase 11 declared. They keep those names
— `task_success`, `strategy_ranking` — so every existing caller of
`intelligence.contracts.registry` sees a trained model appear where an
`UntrainedModel` used to be, without learning anything new.

    SuccessPredictionModel   P(the task succeeds | context)
    StrategyRankingModel     the candidate strategies, ordered, with scores
    FailurePredictionModel   which way it is most likely to go wrong

The rule from phase 11 is unchanged and is why each of these loads lazily from
the model store: **with no trained artefact, they return MODEL_NOT_AVAILABLE.**
There is no default coefficient set, no "prior" that dresses up 0.5 as a
prediction, and no path that produces a confidence without a fitted model
behind it.

Ranking is scoring, not classification. `StrategyRankingModel` evaluates the
same success model once per candidate strategy, holding every other feature
fixed, so the ordering is a statement about the strategies rather than about
the task. That also means a strategy the model never saw can still be ranked —
it lands in the vectoriser's `__unseen__` slot, and the model says its
confidence is low, which is the truth.

Confidence here means something specific and measured: the model's held-out
accuracy above the majority-class baseline, scaled by how familiar the context
is. It is not the predicted probability. A model that is 90% sure of a
prediction it makes badly is not 90% confident, and conflating the two is how
ML output gets over-trusted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from intelligence.contracts import FeatureSpec, MLModel, ModelStatus, Prediction
from learning.algorithms import LogisticRegression, SoftmaxRegression
from learning.dataset import TrainingExample
from learning.features import Vectoriser
from learning.store import ModelRecord, store

log = logging.getLogger("nexus.learning.models")

#: Context fields a caller must supply. Everything else defaults to "unknown",
#: which the vectoriser has a column for.
_CONTEXT_FEATURES = (
    FeatureSpec("application", "category", "Foreground application"),
    FeatureSpec("intent", "category", "Reasoning tier or execution kind", required=False),
    FeatureSpec("environment", "category", "Where the task runs", required=False),
    FeatureSpec("device", "category", "local or remote", required=False),
    FeatureSpec("strategy", "category", "Automation strategy identifier", required=False),
    FeatureSpec("step_count", "number", "Steps in the plan", required=False),
    FeatureSpec("actions", "category", "Tool names in the plan", required=False),
)


def example_from(features: dict[str, Any]) -> TrainingExample:
    """Build the example shape the vectoriser expects from a context dict.

    Unknown keys are ignored rather than rejected: callers pass richer context
    over time, and a ranking request should not fail because someone added a
    field the model was not trained on.
    """
    return TrainingExample(
        task=str(features.get("task", ""))[:300],
        intent=str(features.get("intent", "") or ""),
        application=str(features.get("application", "") or "unknown"),
        device=str(features.get("device", "") or "local"),
        environment=str(features.get("environment", "") or "agent"),
        strategy=str(features.get("strategy", "") or ""),
        actions=[str(a) for a in (features.get("actions") or [])][:40],
        step_count=int(features.get("step_count", 0) or 0),
        recovery_attempts=int(features.get("recovery_attempts", 0) or 0),
        duration_ms=int(features.get("duration_ms", 0) or 0),
        planning_ms=int(features.get("planning_ms", 0) or 0),
        ai_calls=int(features.get("ai_calls", 0) or 0),
    )


@dataclass
class _Loaded:
    record: ModelRecord
    vectoriser: Vectoriser
    estimator: Any


class _StoreBackedModel(MLModel):
    """Shared loading, status and confidence logic."""

    features = _CONTEXT_FEATURES
    #: Overridden per model.
    name = "abstract"

    def __init__(self) -> None:
        self._loaded: _Loaded | None = None
        self._checked = False

    # -- loading --------------------------------------------------------
    def _load(self) -> _Loaded | None:
        if self._loaded is not None:
            return self._loaded
        record = store.active(self.name)
        if record is None:
            self._checked = True
            return None
        try:
            artifact = record.artifact or {}
            vectoriser = Vectoriser.from_dict(artifact.get("vectoriser") or {})
            estimator = self._build_estimator(artifact.get("estimator") or {})
        except Exception as exc:  # noqa: BLE001 - a corrupt artefact is not a crash
            log.warning("could not load model %s: %s", record.model_id, exc)
            self._checked = True
            return None
        self._loaded = _Loaded(record=record, vectoriser=vectoriser, estimator=estimator)
        return self._loaded

    def _build_estimator(self, payload: dict[str, Any]) -> Any:
        raise NotImplementedError

    def reload(self) -> None:
        """Drop the cached artefact. Called after training or a rollback."""
        self._loaded = None
        self._checked = False

    @property
    def status(self) -> ModelStatus:
        return ModelStatus.READY if self._load() is not None else ModelStatus.MODEL_NOT_AVAILABLE

    @property
    def version(self) -> str:  # type: ignore[override]
        loaded = self._load()
        return loaded.record.version if loaded else "0"

    def info(self) -> dict[str, Any]:
        payload = super().info()
        loaded = self._load()
        if loaded is not None:
            payload.update(
                {
                    "model_id": loaded.record.model_id,
                    "dataset_version": loaded.record.dataset_version,
                    "trained_at": loaded.record.trained_at,
                    "algorithm": loaded.record.algorithm,
                    "metrics": loaded.record.metrics,
                }
            )
        return payload

    # -- confidence -----------------------------------------------------
    def _confidence(self, loaded: _Loaded, example: TrainingExample) -> float:
        """How much this model's answer is worth, from what was measured.

        Held-out accuracy above the majority-class baseline, discounted for
        every part of the context the model has never seen. Deliberately not
        the predicted probability.
        """
        holdout = (loaded.record.metrics or {}).get("holdout") or {}
        accuracy = holdout.get("accuracy")
        baseline = holdout.get("baseline_accuracy")
        if accuracy is None or baseline is None:
            return 0.0
        # Normalised lift: how much of the available headroom above the
        # baseline this model actually captured.
        headroom = max(1e-6, 1.0 - float(baseline))
        lift = max(0.0, (float(accuracy) - float(baseline)) / headroom)

        unfamiliar = loaded.vectoriser.unfamiliar(example)
        penalty = 0.5 ** len(unfamiliar)
        return round(max(0.0, min(1.0, lift * penalty)), 4)


class SuccessPredictionModel(_StoreBackedModel):
    """P(success) for a planned task (17.3)."""

    name = "task_success"
    description = "Predicts whether a planned task will succeed, before running it"

    def _build_estimator(self, payload: dict[str, Any]) -> Any:
        estimator = LogisticRegression.from_dict(payload)
        if not estimator.fitted:
            raise ValueError("the stored estimator has no weights")
        return estimator

    async def predict(self, features: dict[str, Any]) -> Prediction:
        loaded = self._load()
        if loaded is None:
            return Prediction.unavailable(
                self.name,
                "0",
                "no trained success model is active; train and validate one first",
            )

        # Availability is checked before the feature schema on purpose: with no
        # model installed, the honest answer to any request -- well-formed or
        # not -- is that there is no model, not that the caller's inputs were
        # wrong. The phase 11 contract depends on this ordering.
        ok, why = self.validate_features(features)
        if not ok:
            return Prediction.failed(self.name, why)

        example = example_from(features)
        try:
            probability = loaded.estimator.predict_proba(
                [loaded.vectoriser.transform(example)]
            )[0]
        except Exception as exc:  # noqa: BLE001
            return Prediction.failed(self.name, f"{type(exc).__name__}: {exc}")

        confidence = self._confidence(loaded, example)
        return Prediction.of(
            self.name,
            loaded.record.version,
            {
                "success_probability": round(float(probability), 4),
                "likely": bool(probability >= 0.5),
                "model_id": loaded.record.model_id,
                "unfamiliar": loaded.vectoriser.unfamiliar(example),
            },
            confidence,
            features={k: features.get(k) for k in ("application", "strategy", "intent")},
        )


class StrategyRankingModel(_StoreBackedModel):
    """Ranks candidate strategies for a task and application (17.2)."""

    name = "strategy_ranking"
    description = "Ranks candidate automation strategies for an application"

    def _build_estimator(self, payload: dict[str, Any]) -> Any:
        estimator = LogisticRegression.from_dict(payload)
        if not estimator.fitted:
            raise ValueError("the stored estimator has no weights")
        return estimator

    def candidates_for(self, application: str) -> list[str]:
        """Strategies this model was trained on for an application."""
        loaded = self._load()
        if loaded is None:
            return []
        known = (loaded.record.metrics or {}).get("candidates") or {}
        return list(known.get(application) or known.get("__all__") or [])

    async def predict(self, features: dict[str, Any]) -> Prediction:
        loaded = self._load()
        if loaded is None:
            return Prediction.unavailable(
                self.name,
                "0",
                "no trained ranking model is active; train and validate one first",
            )

        ok, why = self.validate_features(features)
        if not ok:
            return Prediction.failed(self.name, why)

        application = str(features.get("application", "") or "unknown")
        candidates = [
            str(c) for c in (features.get("candidates") or self.candidates_for(application))
        ]
        if not candidates:
            return Prediction.unavailable(
                self.name,
                loaded.record.version,
                f"no candidate strategies are known for '{application}'",
            )

        example = example_from(features)
        try:
            vectors = [loaded.vectoriser.transform_pair(example, c) for c in candidates]
            scores = loaded.estimator.predict_proba(vectors)
        except Exception as exc:  # noqa: BLE001
            return Prediction.failed(self.name, f"{type(exc).__name__}: {exc}")

        ranked = sorted(
            ({"strategy": c, "score": round(float(s), 4)} for c, s in zip(candidates, scores)),
            key=lambda item: item["score"],
            reverse=True,
        )

        confidence = self._confidence(loaded, example)
        if len(ranked) > 1:
            # A ranking whose top two are indistinguishable is not a ranking.
            # The margin is measured and folded in rather than asserted.
            margin = ranked[0]["score"] - ranked[1]["score"]
            confidence = round(confidence * min(1.0, 0.3 + margin * 4), 4)

        return Prediction.of(
            self.name,
            loaded.record.version,
            {
                "ranked": ranked,
                "best": ranked[0]["strategy"],
                "model_id": loaded.record.model_id,
                "unfamiliar": loaded.vectoriser.unfamiliar(example),
            },
            confidence,
            features={"application": application, "candidates": len(candidates)},
        )


class FailurePredictionModel(_StoreBackedModel):
    """Which way a task is most likely to fail (17.4)."""

    name = "failure_prediction"
    description = "Predicts the likely failure mode of a task before it runs"

    def _build_estimator(self, payload: dict[str, Any]) -> Any:
        estimator = SoftmaxRegression.from_dict(payload)
        if not estimator.fitted:
            raise ValueError("the stored estimator has no weights")
        return estimator

    async def predict(self, features: dict[str, Any]) -> Prediction:
        loaded = self._load()
        if loaded is None:
            return Prediction.unavailable(
                self.name,
                "0",
                (
                    "no trained failure model is active; failures are rarer than "
                    "successes, so this usually means the dataset does not yet "
                    "contain enough labelled failures"
                ),
            )

        ok, why = self.validate_features(features)
        if not ok:
            return Prediction.failed(self.name, why)

        example = example_from(features)
        try:
            distribution = loaded.estimator.predict_proba(
                [loaded.vectoriser.transform(example)]
            )[0]
        except Exception as exc:  # noqa: BLE001
            return Prediction.failed(self.name, f"{type(exc).__name__}: {exc}")

        ranked = sorted(
            ({"mode": mode, "probability": round(float(p), 4)} for mode, p in distribution.items()),
            key=lambda item: item["probability"],
            reverse=True,
        )
        return Prediction.of(
            self.name,
            loaded.record.version,
            {
                "modes": ranked,
                "most_likely": ranked[0]["mode"],
                "model_id": loaded.record.model_id,
                "unfamiliar": loaded.vectoriser.unfamiliar(example),
            },
            self._confidence(loaded, example),
            features={k: features.get(k) for k in ("application", "strategy", "intent")},
        )


success_model = SuccessPredictionModel()
ranking_model = StrategyRankingModel()
failure_model = FailurePredictionModel()


def install() -> None:
    """Put the trained models into the phase 11 registry, under its names.

    `failure_prediction` is a new slot; the other two replace the declared
    placeholders, so a caller that has been asking `registry.get("task_success")`
    since phase 11 now gets a model that can actually answer.
    """
    from intelligence.contracts import registry

    registry.replace(success_model)
    registry.replace(ranking_model)
    if registry.get(failure_model.name) is None:
        registry.register(failure_model)


def reload_all() -> None:
    for model in (success_model, ranking_model, failure_model):
        model.reload()
