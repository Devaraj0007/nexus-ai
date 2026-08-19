"""Evaluation (phase 17, step 17.7).

Numbers only from held-out data, and every number carries the support it was
computed from. A precision of 1.00 over three examples is not a good model, it
is three examples, and a report that shows one without the other is how a
project ends up believing its own marketing.

Three kinds of measurement:

**Binary quality** — accuracy, precision, recall, F1 and the Brier score, plus
the confusion counts they were derived from. The majority-class baseline is
computed alongside every one of them, because on an 84%-success corpus a model
that always says "success" scores 84% and has learned nothing.

**Multi-class quality** — per-class precision and recall with macro-F1, and the
full confusion matrix. Macro rather than micro on purpose: micro-averaging on
an imbalanced problem reports the majority class's performance wearing an
average's clothes.

**Policy comparison** — baseline strategy selection against ML strategy
selection, which is the claim phase 17 actually has to support. The method is
direct matching on held-out rows: a policy is scored on the examples where the
strategy it would have chosen is the strategy that was actually taken, because
those are the only rows whose outcome is known for that choice. That is an
honest estimator with a real limitation, stated in the result: it measures the
policies on the slices where they agree with history, and when either slice is
too small the comparison reports `comparable: False` rather than a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from learning.dataset import Dataset, TrainingExample

#: Below this many matched examples a policy comparison is not reported.
MIN_COMPARISON_SUPPORT = 10


def _safe_divide(numerator: float, denominator: float) -> float | None:
    """None, not 0.0, when the denominator is empty.

    A precision with no predicted positives is undefined. Reporting it as zero
    tells the reader the model was wrong, when in fact it never guessed.
    """
    return round(numerator / denominator, 4) if denominator else None


@dataclass
class BinaryMetrics:
    """Held-out quality of a binary classifier, with its baseline."""

    support: int = 0
    positives: int = 0
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    brier: float | None = None
    baseline_accuracy: float | None = None
    threshold: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "support": self.support,
            "positives": self.positives,
            "confusion": {
                "true_positives": self.true_positives,
                "false_positives": self.false_positives,
                "true_negatives": self.true_negatives,
                "false_negatives": self.false_negatives,
            },
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "brier": self.brier,
            "baseline_accuracy": self.baseline_accuracy,
            "beats_baseline": (
                None
                if self.accuracy is None or self.baseline_accuracy is None
                else bool(self.accuracy > self.baseline_accuracy)
            ),
            "threshold": self.threshold,
        }


def evaluate_binary(
    probabilities: list[float], labels: list[int], *, threshold: float = 0.5
) -> BinaryMetrics:
    """Score predicted probabilities against the truth."""
    if len(probabilities) != len(labels):
        raise ValueError("predictions and labels disagree in length")

    metrics = BinaryMetrics(support=len(labels), threshold=threshold)
    if not labels:
        return metrics

    metrics.positives = sum(labels)
    for probability, label in zip(probabilities, labels):
        predicted = 1 if probability >= threshold else 0
        if predicted == 1 and label == 1:
            metrics.true_positives += 1
        elif predicted == 1 and label == 0:
            metrics.false_positives += 1
        elif predicted == 0 and label == 0:
            metrics.true_negatives += 1
        else:
            metrics.false_negatives += 1

    correct = metrics.true_positives + metrics.true_negatives
    metrics.accuracy = _safe_divide(correct, metrics.support)
    metrics.precision = _safe_divide(
        metrics.true_positives, metrics.true_positives + metrics.false_positives
    )
    metrics.recall = _safe_divide(
        metrics.true_positives, metrics.true_positives + metrics.false_negatives
    )
    if metrics.precision and metrics.recall:
        metrics.f1 = round(
            2 * metrics.precision * metrics.recall / (metrics.precision + metrics.recall), 4
        )
    metrics.brier = round(
        sum((p - label) ** 2 for p, label in zip(probabilities, labels)) / len(labels), 4
    )

    # Always predicting the majority class. The bar a model has to clear.
    majority = max(metrics.positives, metrics.support - metrics.positives)
    metrics.baseline_accuracy = _safe_divide(majority, metrics.support)
    return metrics


@dataclass
class MulticlassMetrics:
    support: int = 0
    accuracy: float | None = None
    macro_f1: float | None = None
    per_class: dict[str, dict[str, Any]] = field(default_factory=dict)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    baseline_accuracy: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "support": self.support,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "per_class": self.per_class,
            "confusion": self.confusion,
            "baseline_accuracy": self.baseline_accuracy,
            "beats_baseline": (
                None
                if self.accuracy is None or self.baseline_accuracy is None
                else bool(self.accuracy > self.baseline_accuracy)
            ),
        }


def evaluate_multiclass(
    predictions: list[str], labels: list[str]
) -> MulticlassMetrics:
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels disagree in length")

    metrics = MulticlassMetrics(support=len(labels))
    if not labels:
        return metrics

    classes = sorted(set(labels) | set(predictions))
    confusion = {actual: {predicted: 0 for predicted in classes} for actual in classes}
    for predicted, actual in zip(predictions, labels):
        confusion[actual][predicted] += 1
    metrics.confusion = confusion

    correct = sum(confusion[label][label] for label in classes)
    metrics.accuracy = _safe_divide(correct, metrics.support)

    f1s: list[float] = []
    for label in classes:
        true_positives = confusion[label][label]
        predicted_positives = sum(confusion[a][label] for a in classes)
        actual_positives = sum(confusion[label].values())
        precision = _safe_divide(true_positives, predicted_positives)
        recall = _safe_divide(true_positives, actual_positives)
        f1 = (
            round(2 * precision * recall / (precision + recall), 4)
            if precision and recall
            else None
        )
        if f1 is not None:
            f1s.append(f1)
        metrics.per_class[label] = {
            "support": actual_positives,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    metrics.macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else None
    majority = max(sum(confusion[label].values()) for label in classes)
    metrics.baseline_accuracy = _safe_divide(majority, metrics.support)
    return metrics


@dataclass
class PolicyComparison:
    """Baseline strategy selection against ML strategy selection."""

    baseline_support: int = 0
    baseline_success_rate: float | None = None
    ml_support: int = 0
    ml_success_rate: float | None = None
    agreement: float | None = None
    comparable: bool = False
    reason: str = ""
    method: str = "direct matching on held-out rows"

    @property
    def difference(self) -> float | None:
        if self.baseline_success_rate is None or self.ml_success_rate is None:
            return None
        return round(self.ml_success_rate - self.baseline_success_rate, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "baseline": {
                "support": self.baseline_support,
                "success_rate": self.baseline_success_rate,
            },
            "ml": {"support": self.ml_support, "success_rate": self.ml_success_rate},
            "difference": self.difference,
            "agreement": self.agreement,
            "comparable": self.comparable,
            "reason": self.reason,
            "improvement_claimed": bool(
                self.comparable and (self.difference or 0) > 0
            ),
        }


def baseline_policy(train: Dataset) -> Callable[[TrainingExample], str]:
    """The strategy with the best observed success rate per application.

    This is the honest baseline, and a strong one: it is what a careful
    developer would hardcode after reading the telemetry. Beating a
    majority-vote strawman would prove nothing.
    """
    stats: dict[str, dict[str, list[int]]] = {}
    for example in train.examples:
        if not example.strategy:
            continue
        stats.setdefault(example.application, {}).setdefault(example.strategy, []).append(
            1 if example.success else 0
        )

    best: dict[str, str] = {}
    for application, strategies in stats.items():
        ranked = sorted(
            strategies.items(),
            key=lambda item: (sum(item[1]) / len(item[1]), len(item[1])),
            reverse=True,
        )
        if ranked:
            best[application] = ranked[0][0]

    overall: dict[str, list[int]] = {}
    for example in train.examples:
        if example.strategy:
            overall.setdefault(example.strategy, []).append(1 if example.success else 0)
    global_best = (
        max(overall.items(), key=lambda item: (sum(item[1]) / len(item[1]), len(item[1])))[0]
        if overall
        else ""
    )

    def choose(example: TrainingExample) -> str:
        return best.get(example.application, global_best)

    return choose


def compare_policies(
    test: Dataset,
    baseline: Callable[[TrainingExample], str],
    ml: Callable[[TrainingExample], str],
) -> PolicyComparison:
    """Score two selection policies on held-out data by direct matching.

    Each policy is credited only with rows where its choice is what actually
    happened, because that is the only outcome anyone observed for that choice.
    Where either slice is too thin, the result says so instead of reporting a
    difference computed from a handful of rows.
    """
    comparison = PolicyComparison()
    if not test.examples:
        comparison.reason = "the held-out set is empty"
        return comparison

    baseline_hits: list[int] = []
    ml_hits: list[int] = []
    agreements = 0

    for example in test.examples:
        baseline_choice = baseline(example)
        ml_choice = ml(example)
        if baseline_choice == ml_choice:
            agreements += 1
        if baseline_choice and baseline_choice == example.strategy:
            baseline_hits.append(1 if example.success else 0)
        if ml_choice and ml_choice == example.strategy:
            ml_hits.append(1 if example.success else 0)

    comparison.agreement = round(agreements / len(test.examples), 4)
    comparison.baseline_support = len(baseline_hits)
    comparison.ml_support = len(ml_hits)
    comparison.baseline_success_rate = (
        round(sum(baseline_hits) / len(baseline_hits), 4) if baseline_hits else None
    )
    comparison.ml_success_rate = (
        round(sum(ml_hits) / len(ml_hits), 4) if ml_hits else None
    )

    if (
        comparison.baseline_support < MIN_COMPARISON_SUPPORT
        or comparison.ml_support < MIN_COMPARISON_SUPPORT
    ):
        comparison.comparable = False
        comparison.reason = (
            f"matched support is too small to compare "
            f"(baseline {comparison.baseline_support}, ML {comparison.ml_support}; "
            f"{MIN_COMPARISON_SUPPORT} needed each)"
        )
        return comparison

    comparison.comparable = True
    comparison.reason = (
        "measured on held-out rows where each policy's choice matches what was "
        "actually run"
    )
    return comparison
