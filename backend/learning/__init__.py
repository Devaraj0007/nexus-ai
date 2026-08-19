"""Nexus adaptive machine learning (phase 17).

Phases 11 to 16 produced structured execution data. This package learns from
it: which strategy is most likely to succeed for this task, in this
application, on this device — and how sure of that anyone should be.

``labels``
    What a row is labelled with, including the failure taxonomy. Policy blocks
    and denied permissions are labelled as decisions and kept out of the
    failure model, so nothing can learn to route around the security layer.
``dataset``
    Telemetry rows to versioned training examples, with a content hash, a
    deterministic split, and a second check that no forbidden field got in.
``features``
    The fitted vectoriser, shared by training and serving. Its feature list is
    deliberately restricted to what is known *before* a task runs.
``algorithms``
    Logistic and softmax regression in numpy. Real gradient descent, real
    regularisation, reported convergence.
``models``
    The three trained models, filling the slots phase 11 declared. With no
    trained artefact they return `MODEL_NOT_AVAILABLE`, exactly as before.
``training``
    One function per model, each producing a candidate with held-out metrics.
``evaluation``
    Accuracy, precision, recall, F1, Brier, confusion matrices, and the
    baseline-versus-ML policy comparison — every number with its support.
``store``
    Versioned records and the deployment lifecycle. A candidate cannot be
    activated; validation is computed from measured metrics, not asserted.
``applications``
    Per-application strategy performance, measured and written back into the
    phase 11 profiles as evidence rather than assumption.
``loop``
    Ranking advice, with explicit degradation to measured history and then to
    nothing at all.
``manager``
    The lifecycle: train, validate, activate, roll back.

Two rules run through the package. **ML advises; it never authorises.** A
ranking chooses between options that are each independently gated by policy,
permission and verification, and nothing in this package can alter any of the
three. **No number is invented.** An unmeasurable rate is `None`, an untrained
model says so, and a comparison without enough support reports
`comparable: False` instead of a difference.
"""

from __future__ import annotations

from learning.dataset import Dataset, TrainingExample, build
from learning.labels import FailureMode
from learning.loop import AdviceSource, StrategyAdvice, advise
from learning.manager import manager
from learning.models import (
    FailurePredictionModel,
    StrategyRankingModel,
    SuccessPredictionModel,
    failure_model,
    ranking_model,
    success_model,
)
from learning.store import ModelRecord, ModelState, store

__all__ = [
    "Dataset",
    "TrainingExample",
    "build",
    "FailureMode",
    "AdviceSource",
    "StrategyAdvice",
    "advise",
    "manager",
    "SuccessPredictionModel",
    "StrategyRankingModel",
    "FailurePredictionModel",
    "success_model",
    "ranking_model",
    "failure_model",
    "ModelRecord",
    "ModelState",
    "store",
]
