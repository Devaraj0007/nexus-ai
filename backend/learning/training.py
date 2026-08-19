"""Training (phase 17, steps 17.2 to 17.7).

One function per model, each producing a `ModelRecord` in the CANDIDATE state
with its held-out metrics attached. Nothing here activates anything: training
and deployment are separate acts, and the gate between them lives in
`learning.store`.

The split is deterministic and fitted only on the training half — the
vectoriser's vocabulary and scaling come from the training set alone, because
fitting them on everything leaks the held-out rows into the model and inflates
every number that follows.

What each model is trained on, and why they differ:

**Success** learns from every example. The question is "will this task work",
and a task with only one possible strategy is still evidence about that.

**Ranking** learns only from applications where more than one strategy was ever
observed. That is the whole difference and it is deliberate: a ranker fitted on
contexts where no choice existed would learn the base rate of the only option
available, and then confidently rank alternatives it has never seen chosen.

**Failure** learns only from failures with a *derivable* mode, excluding the
decision modes — a policy block and a denied permission are answers, not
defects. Usually that leaves too few rows, and the honest result is then a
report with no model rather than a classifier fitted to four examples.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from learning.algorithms import LogisticRegression, SoftmaxRegression
from learning.dataset import Dataset, TrainingExample, build
from learning.evaluation import (
    baseline_policy,
    compare_policies,
    evaluate_binary,
    evaluate_multiclass,
)
from learning.features import Vectoriser
from learning.labels import FailureMode, trainable
from learning.store import ModelRecord, ModelState, store

log = logging.getLogger("nexus.learning.training")

#: Failure classes needed before a multi-class model is worth fitting.
MIN_FAILURE_CLASSES = 2

#: Labelled failures needed in total.
MIN_FAILURE_ROWS = 30


@dataclass
class TrainingReport:
    """What one training run produced — including nothing, with a reason."""

    name: str
    trained: bool = False
    record: ModelRecord | None = None
    reason: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trained": self.trained,
            "model_id": self.record.model_id if self.record else "",
            "state": self.record.state.value if self.record else "",
            "reason": self.reason,
            "metrics": self.metrics,
        }


def _record(
    *,
    name: str,
    algorithm: str,
    dataset: Dataset,
    train: Dataset,
    test: Dataset,
    vectoriser: Vectoriser,
    estimator: Any,
    metrics: dict[str, Any],
) -> ModelRecord:
    record = ModelRecord(
        name=name,
        version=store.next_version(name),
        dataset_version=dataset.version,
        algorithm=algorithm,
        state=ModelState.CANDIDATE,
        metrics=metrics,
        artifact={
            "vectoriser": vectoriser.to_dict(),
            "estimator": estimator.to_dict(),
        },
        training_examples=len(train),
        evaluation_examples=len(test),
    )
    return store.save(record)


def train_success(dataset: Dataset | None = None) -> TrainingReport:
    """Fit P(success | context, strategy) and evaluate it on held-out data."""
    dataset = dataset if dataset is not None else build()
    report = TrainingReport(name="task_success")

    ok, why = dataset.trainable(binary=True)
    if not ok:
        report.reason = why
        return report

    train, test = dataset.split()
    if not test.examples:
        report.reason = "the split produced no held-out examples"
        return report

    vectoriser = Vectoriser.fit(train, include_strategy=True)
    estimator = LogisticRegression().fit(
        vectoriser.transform_all(train), [1 if e.success else 0 for e in train.examples]
    )

    probabilities = estimator.predict_proba(vectoriser.transform_all(test))
    holdout = evaluate_binary(probabilities, [1 if e.success else 0 for e in test.examples])
    in_sample = evaluate_binary(
        estimator.predict_proba(vectoriser.transform_all(train)),
        [1 if e.success else 0 for e in train.examples],
    )

    metrics = {
        "holdout": holdout.to_dict(),
        "in_sample": in_sample.to_dict(),
        "converged": estimator.converged,
        "iterations": estimator.iterations,
        "final_loss": estimator.final_loss,
        "features": len(vectoriser.names),
    }
    record = _record(
        name=report.name,
        algorithm="logistic_regression",
        dataset=dataset,
        train=train,
        test=test,
        vectoriser=vectoriser,
        estimator=estimator,
        metrics=metrics,
    )
    report.trained = True
    report.record = record
    report.metrics = metrics
    report.reason = "fitted and evaluated on held-out data"
    return report


def _multi_strategy(dataset: Dataset) -> Dataset:
    """Only the applications where a choice of strategy actually existed."""
    per_application: dict[str, set[str]] = {}
    for example in dataset.examples:
        per_application.setdefault(example.application, set()).add(example.strategy)
    choosable = {app for app, strategies in per_application.items() if len(strategies) > 1}
    return dataset.filter(lambda e: e.application in choosable)


def train_ranking(dataset: Dataset | None = None) -> TrainingReport:
    """Fit the strategy ranker and compare it against the baseline policy."""
    dataset = dataset if dataset is not None else build()
    report = TrainingReport(name="strategy_ranking")

    choosable = _multi_strategy(dataset)
    ok, why = choosable.trainable(binary=True)
    if not ok:
        report.reason = (
            f"{why} (only applications with more than one observed strategy are "
            "used for ranking)"
        )
        return report

    train, test = choosable.split()
    if not test.examples:
        report.reason = "the split produced no held-out examples"
        return report

    vectoriser = Vectoriser.fit(train, include_strategy=True)
    estimator = LogisticRegression().fit(
        vectoriser.transform_all(train), [1 if e.success else 0 for e in train.examples]
    )

    holdout = evaluate_binary(
        estimator.predict_proba(vectoriser.transform_all(test)),
        [1 if e.success else 0 for e in test.examples],
    )

    # The candidate universe, stored with the model so serving and training
    # agree on what may be ranked.
    candidates: dict[str, list[str]] = {}
    for example in train.examples:
        candidates.setdefault(example.application, [])
        if example.strategy and example.strategy not in candidates[example.application]:
            candidates[example.application].append(example.strategy)
    candidates["__all__"] = sorted({e.strategy for e in train.examples if e.strategy})

    def ml_choice(example: TrainingExample) -> str:
        options = candidates.get(example.application) or candidates["__all__"]
        if not options:
            return ""
        vectors = [vectoriser.transform_pair(example, option) for option in options]
        scores = estimator.predict_proba(vectors)
        return max(zip(options, scores), key=lambda item: item[1])[0]

    comparison = compare_policies(test, baseline_policy(train), ml_choice)

    metrics = {
        "holdout": holdout.to_dict(),
        "policy_comparison": comparison.to_dict(),
        "candidates": candidates,
        "converged": estimator.converged,
        "iterations": estimator.iterations,
        "final_loss": estimator.final_loss,
        "features": len(vectoriser.names),
        "applications_with_choice": sorted(
            {e.application for e in choosable.examples}
        ),
    }
    record = _record(
        name=report.name,
        algorithm="logistic_regression",
        dataset=dataset,
        train=train,
        test=test,
        vectoriser=vectoriser,
        estimator=estimator,
        metrics=metrics,
    )
    report.trained = True
    report.record = record
    report.metrics = metrics
    report.reason = "fitted on applications where more than one strategy was observed"
    return report


def train_failure(dataset: Dataset | None = None) -> TrainingReport:
    """Fit the failure-mode classifier, if the dataset can support one."""
    dataset = dataset if dataset is not None else build()
    report = TrainingReport(name="failure_prediction")

    failures = dataset.filter(
        lambda e: not e.success and trainable(e.failure_mode)
    )
    classes = {e.failure_mode.value for e in failures.examples}

    if len(failures) < MIN_FAILURE_ROWS:
        report.reason = (
            f"{len(failures)} labelled failure(s) with a derivable mode; "
            f"{MIN_FAILURE_ROWS} are needed. Decision outcomes (policy blocks, "
            "denied permissions, cancellations) are deliberately excluded."
        )
        return report
    if len(classes) < MIN_FAILURE_CLASSES:
        report.reason = (
            f"only {len(classes)} failure mode(s) present "
            f"({', '.join(sorted(classes)) or 'none'}); a classifier needs at least "
            f"{MIN_FAILURE_CLASSES}"
        )
        return report

    train, test = failures.split()
    if not test.examples:
        report.reason = "the split produced no held-out examples"
        return report

    vectoriser = Vectoriser.fit(train, include_strategy=True)
    estimator = SoftmaxRegression().fit(
        vectoriser.transform_all(train), [e.failure_mode.value for e in train.examples]
    )

    holdout = evaluate_multiclass(
        estimator.predict(vectoriser.transform_all(test)),
        [e.failure_mode.value for e in test.examples],
    )

    metrics = {
        "holdout": holdout.to_dict(),
        "classes": estimator.classes,
        "converged": estimator.converged,
        "iterations": estimator.iterations,
        "final_loss": estimator.final_loss,
        "features": len(vectoriser.names),
    }
    record = _record(
        name=report.name,
        algorithm="softmax_regression",
        dataset=dataset,
        train=train,
        test=test,
        vectoriser=vectoriser,
        estimator=estimator,
        metrics=metrics,
    )
    report.trained = True
    report.record = record
    report.metrics = metrics
    report.reason = f"fitted on {len(train)} labelled failures across {len(classes)} modes"
    return report


def train_all(dataset: Dataset | None = None) -> list[TrainingReport]:
    """Train every model from one dataset build, so they share a version."""
    dataset = dataset if dataset is not None else build()
    return [train_success(dataset), train_ranking(dataset), train_failure(dataset)]


__all__ = [
    "TrainingReport",
    "train_success",
    "train_ranking",
    "train_failure",
    "train_all",
    "FailureMode",
]
