"""The learning algorithms (phase 17).

Two classifiers, implemented here rather than imported: scikit-learn is not a
dependency of this project, and adding a 60 MB dependency tree to fit a
logistic regression on a few thousand rows would be a worse trade than writing
the thirty lines of gradient descent. numpy already ships.

Both are *real* — they minimise a real loss by gradient descent, they
regularise, they converge or report that they did not, and their probabilities
come out of the fitted weights rather than out of a table of plausible numbers.

    LogisticRegression   binary: will this succeed
    SoftmaxRegression    multi-class: which way will it fail

Three details that matter for honesty rather than accuracy:

**Class weighting is on by default.** Nexus succeeds most of the time, so an
unweighted model can reach 85% accuracy by predicting "success" every time and
learn nothing. Weighting the minority class makes the loss care about the rows
that matter, and the evaluation reports precision and recall precisely so that
the "always yes" degenerate solution is visible when it happens.

**Convergence is reported, not assumed.** `converged` is False when the loss
was still moving when the iteration budget ran out, and the model records it.

**Probabilities are not calibrated confidences.** A logistic model's output is
a fitted probability, and the evaluation measures how well it matches observed
frequencies (Brier score). Nothing here claims a calibrated confidence it has
not measured.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy

log = logging.getLogger("nexus.learning.algorithms")

#: Iterations of full-batch gradient descent. Enough for a convex problem of
#: this size; convergence is checked rather than trusted.
MAX_ITERATIONS = 600

#: Stop when the loss stops moving by more than this.
TOLERANCE = 1e-6


def _sigmoid(z: numpy.ndarray) -> numpy.ndarray:
    # The stable form: exp of a large positive z overflows, and a NaN here
    # would silently poison every weight downstream.
    out = numpy.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + numpy.exp(-z[positive]))
    exponential = numpy.exp(z[~positive])
    out[~positive] = exponential / (1.0 + exponential)
    return out


def _softmax(z: numpy.ndarray) -> numpy.ndarray:
    shifted = z - z.max(axis=1, keepdims=True)
    exponential = numpy.exp(shifted)
    return exponential / exponential.sum(axis=1, keepdims=True)


@dataclass
class LogisticRegression:
    """Binary classifier by full-batch gradient descent with L2."""

    learning_rate: float = 0.5
    l2: float = 0.01
    max_iterations: int = MAX_ITERATIONS
    class_weight: bool = True
    weights: list[float] = field(default_factory=list)
    converged: bool = False
    iterations: int = 0
    final_loss: float | None = None
    trained_on: int = 0

    @property
    def fitted(self) -> bool:
        return bool(self.weights)

    def fit(self, X: list[list[float]], y: list[int]) -> "LogisticRegression":
        matrix = numpy.asarray(X, dtype=numpy.float64)
        target = numpy.asarray(y, dtype=numpy.float64)
        if matrix.ndim != 2 or matrix.shape[0] != target.shape[0]:
            raise ValueError("feature matrix and labels disagree in length")
        if matrix.shape[0] == 0:
            raise ValueError("cannot fit on an empty dataset")

        samples, width = matrix.shape
        weights = numpy.zeros(width, dtype=numpy.float64)

        if self.class_weight:
            positives = float(target.sum())
            negatives = float(samples - positives)
            # Weight each class by the inverse of its frequency, so a rare
            # failure costs as much to miss as a common success.
            positive_weight = samples / (2.0 * positives) if positives else 0.0
            negative_weight = samples / (2.0 * negatives) if negatives else 0.0
            sample_weight = numpy.where(target > 0.5, positive_weight, negative_weight)
        else:
            sample_weight = numpy.ones(samples, dtype=numpy.float64)

        previous = None
        for iteration in range(1, self.max_iterations + 1):
            predictions = _sigmoid(matrix @ weights)
            error = (predictions - target) * sample_weight
            gradient = (matrix.T @ error) / samples
            gradient[:-1] += self.l2 * weights[:-1]  # never penalise the bias
            weights -= self.learning_rate * gradient

            loss = _log_loss(target, _sigmoid(matrix @ weights), sample_weight)
            self.iterations = iteration
            if previous is not None and abs(previous - loss) < TOLERANCE:
                self.converged = True
                previous = loss
                break
            previous = loss

        self.weights = [float(w) for w in weights]
        self.final_loss = float(previous) if previous is not None else None
        self.trained_on = samples
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        if not self.fitted:
            raise RuntimeError("this model has not been fitted")
        matrix = numpy.asarray(X, dtype=numpy.float64)
        weights = numpy.asarray(self.weights, dtype=numpy.float64)
        if matrix.shape[1] != weights.shape[0]:
            raise ValueError(
                f"feature width {matrix.shape[1]} does not match the fitted "
                f"model's {weights.shape[0]}"
            )
        return [float(p) for p in _sigmoid(matrix @ weights)]

    def predict(self, X: list[list[float]], *, threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "logistic_regression",
            "weights": self.weights,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "class_weight": self.class_weight,
            "converged": self.converged,
            "iterations": self.iterations,
            "final_loss": self.final_loss,
            "trained_on": self.trained_on,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LogisticRegression":
        model = cls(
            learning_rate=float(payload.get("learning_rate", 0.5)),
            l2=float(payload.get("l2", 0.01)),
            class_weight=bool(payload.get("class_weight", True)),
        )
        model.weights = [float(w) for w in (payload.get("weights") or [])]
        model.converged = bool(payload.get("converged", False))
        model.iterations = int(payload.get("iterations", 0))
        model.final_loss = payload.get("final_loss")
        model.trained_on = int(payload.get("trained_on", 0))
        return model


@dataclass
class SoftmaxRegression:
    """Multi-class classifier, same machinery with a softmax head."""

    learning_rate: float = 0.5
    l2: float = 0.01
    max_iterations: int = MAX_ITERATIONS
    classes: list[str] = field(default_factory=list)
    weights: list[list[float]] = field(default_factory=list)
    converged: bool = False
    iterations: int = 0
    final_loss: float | None = None
    trained_on: int = 0

    @property
    def fitted(self) -> bool:
        return bool(self.weights) and bool(self.classes)

    def fit(self, X: list[list[float]], y: list[str]) -> "SoftmaxRegression":
        matrix = numpy.asarray(X, dtype=numpy.float64)
        if matrix.shape[0] != len(y):
            raise ValueError("feature matrix and labels disagree in length")
        if matrix.shape[0] == 0:
            raise ValueError("cannot fit on an empty dataset")

        self.classes = sorted(set(y))
        if len(self.classes) < 2:
            raise ValueError("a classifier needs at least two classes to learn")

        index = {label: i for i, label in enumerate(self.classes)}
        samples, width = matrix.shape
        one_hot = numpy.zeros((samples, len(self.classes)), dtype=numpy.float64)
        for row, label in enumerate(y):
            one_hot[row, index[label]] = 1.0

        # Inverse-frequency weighting again: the rare failure modes are the
        # ones worth predicting, and they are rare by definition.
        counts = one_hot.sum(axis=0)
        class_weight = numpy.where(counts > 0, samples / (len(self.classes) * counts), 0.0)
        sample_weight = (one_hot * class_weight).sum(axis=1, keepdims=True)

        weights = numpy.zeros((width, len(self.classes)), dtype=numpy.float64)
        previous = None
        for iteration in range(1, self.max_iterations + 1):
            probabilities = _softmax(matrix @ weights)
            gradient = (matrix.T @ ((probabilities - one_hot) * sample_weight)) / samples
            gradient[:-1, :] += self.l2 * weights[:-1, :]
            weights -= self.learning_rate * gradient

            probabilities = _softmax(matrix @ weights)
            loss = float(
                -(one_hot * numpy.log(numpy.clip(probabilities, 1e-12, 1.0))
                  * sample_weight).sum() / samples
            )
            self.iterations = iteration
            if previous is not None and abs(previous - loss) < TOLERANCE:
                self.converged = True
                previous = loss
                break
            previous = loss

        self.weights = [[float(v) for v in row] for row in weights]
        self.final_loss = float(previous) if previous is not None else None
        self.trained_on = samples
        return self

    def predict_proba(self, X: list[list[float]]) -> list[dict[str, float]]:
        if not self.fitted:
            raise RuntimeError("this model has not been fitted")
        matrix = numpy.asarray(X, dtype=numpy.float64)
        weights = numpy.asarray(self.weights, dtype=numpy.float64)
        if matrix.shape[1] != weights.shape[0]:
            raise ValueError(
                f"feature width {matrix.shape[1]} does not match the fitted "
                f"model's {weights.shape[0]}"
            )
        probabilities = _softmax(matrix @ weights)
        return [
            {label: float(row[i]) for i, label in enumerate(self.classes)}
            for row in probabilities
        ]

    def predict(self, X: list[list[float]]) -> list[str]:
        return [
            max(row.items(), key=lambda item: item[1])[0] for row in self.predict_proba(X)
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "softmax_regression",
            "classes": self.classes,
            "weights": self.weights,
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "converged": self.converged,
            "iterations": self.iterations,
            "final_loss": self.final_loss,
            "trained_on": self.trained_on,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SoftmaxRegression":
        model = cls(
            learning_rate=float(payload.get("learning_rate", 0.5)),
            l2=float(payload.get("l2", 0.01)),
        )
        model.classes = [str(c) for c in (payload.get("classes") or [])]
        model.weights = [[float(v) for v in row] for row in (payload.get("weights") or [])]
        model.converged = bool(payload.get("converged", False))
        model.iterations = int(payload.get("iterations", 0))
        model.final_loss = payload.get("final_loss")
        model.trained_on = int(payload.get("trained_on", 0))
        return model


def _log_loss(
    target: numpy.ndarray, predictions: numpy.ndarray, weight: numpy.ndarray
) -> float:
    clipped = numpy.clip(predictions, 1e-12, 1.0 - 1e-12)
    losses = -(target * numpy.log(clipped) + (1 - target) * numpy.log(1 - clipped))
    return float((losses * weight).mean())
