"""Model versioning and deployment state (phase 17, step 17.6).

Every trained model is a record on disk: an id, a version, the dataset version
it was fitted on, when it was trained, the algorithm, its held-out metrics, its
deployment state, and the weights themselves.

The lifecycle is the spec's, and the transitions are enforced rather than
documented:

    CANDIDATE  -> VALIDATED  when held-out metrics clear the gate
    VALIDATED  -> ACTIVE     when someone deploys it
    ACTIVE     -> SUPERSEDED when a newer model is activated
    any        -> REJECTED   when its metrics do not clear the gate

**A candidate cannot be activated.** `activate` raises on anything that has not
been validated, and validation is not a flag a caller passes — it is computed
from the metrics recorded at training time, by `gate`, which asks three
questions: is there enough held-out support, does it beat the majority-class
baseline, and is the minority class actually being predicted. That last one
matters more than it looks: a model that scores 85% by never predicting failure
passes the first two and is worthless for the thing it exists to do.

Rollback restores the previously active version of the same model name, which
is why superseded records are kept rather than deleted. A model store you
cannot roll back from is not versioned, it is overwritten.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from app.config import settings

log = logging.getLogger("nexus.learning.store")

#: Held-out examples a model must have been evaluated on before it can be
#: validated. Below this the metrics are noise wearing a decimal point.
MIN_EVALUATION_SUPPORT = 20

#: How much better than the majority-class baseline a model must be to earn
#: deployment. Equal is not better: the baseline needs no model.
MIN_BASELINE_MARGIN = 0.01

#: A binary model must actually predict the minority class sometimes. Recall
#: below this means it has learned to say "yes" and nothing else.
MIN_MINORITY_RECALL = 0.10


class ModelState(str, Enum):
    CANDIDATE = "candidate"
    VALIDATED = "validated"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ROLLED_BACK = "rolled_back"
    REJECTED = "rejected"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ModelRecord:
    """One trained artefact and everything known about it."""

    model_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str = ""
    version: str = "1"
    dataset_version: str = ""
    algorithm: str = ""
    trained_at: str = field(default_factory=_now)
    state: ModelState = ModelState.CANDIDATE
    metrics: dict[str, Any] = field(default_factory=dict)
    #: Weights plus the fitted vectoriser. No raw training data, ever.
    artifact: dict[str, Any] = field(default_factory=dict)
    training_examples: int = 0
    evaluation_examples: int = 0
    notes: str = ""
    activated_at: str = ""
    superseded_by: str = ""

    @property
    def deployable(self) -> bool:
        return self.state in {ModelState.VALIDATED, ModelState.ACTIVE}

    def to_dict(self, *, include_artifact: bool = False) -> dict[str, Any]:
        payload = {
            "model_id": self.model_id,
            "name": self.name,
            "version": self.version,
            "dataset_version": self.dataset_version,
            "algorithm": self.algorithm,
            "trained_at": self.trained_at,
            "state": self.state.value,
            "metrics": self.metrics,
            "training_examples": self.training_examples,
            "evaluation_examples": self.evaluation_examples,
            "notes": self.notes,
            "activated_at": self.activated_at,
            "superseded_by": self.superseded_by,
        }
        if include_artifact:
            payload["artifact"] = self.artifact
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ModelRecord":
        return cls(
            model_id=str(payload.get("model_id", "")),
            name=str(payload.get("name", "")),
            version=str(payload.get("version", "1")),
            dataset_version=str(payload.get("dataset_version", "")),
            algorithm=str(payload.get("algorithm", "")),
            trained_at=str(payload.get("trained_at", "")),
            state=ModelState(str(payload.get("state", ModelState.CANDIDATE.value))),
            metrics=dict(payload.get("metrics") or {}),
            artifact=dict(payload.get("artifact") or {}),
            training_examples=int(payload.get("training_examples", 0) or 0),
            evaluation_examples=int(payload.get("evaluation_examples", 0) or 0),
            notes=str(payload.get("notes", "")),
            activated_at=str(payload.get("activated_at", "")),
            superseded_by=str(payload.get("superseded_by", "")),
        )


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "reasons": self.reasons}


def gate(record: ModelRecord) -> GateResult:
    """Whether this model's own held-out metrics earn it a deployment.

    Computed from what was measured. There is no argument a caller can pass to
    make a bad model validate.
    """
    reasons: list[str] = []
    metrics = record.metrics or {}
    holdout = metrics.get("holdout") or {}

    support = int(holdout.get("support", 0) or 0)
    if support < MIN_EVALUATION_SUPPORT:
        reasons.append(
            f"evaluated on {support} held-out example(s); "
            f"{MIN_EVALUATION_SUPPORT} are required"
        )

    accuracy = holdout.get("accuracy")
    baseline = holdout.get("baseline_accuracy")
    if accuracy is None or baseline is None:
        reasons.append("no held-out accuracy was measured")
    elif accuracy < baseline + MIN_BASELINE_MARGIN:
        reasons.append(
            f"held-out accuracy {accuracy} does not beat the majority-class "
            f"baseline {baseline} by {MIN_BASELINE_MARGIN}"
        )

    if "recall" in holdout:
        recall = holdout.get("recall")
        if recall is None:
            reasons.append(
                "the model never predicted the positive class on held-out data"
            )
        elif recall < MIN_MINORITY_RECALL:
            reasons.append(
                f"recall {recall} is below {MIN_MINORITY_RECALL}: the model is "
                "not usefully predicting the class it exists to predict"
            )

    return GateResult(passed=not reasons, reasons=reasons)


class ModelStore:
    """Versioned model records on disk."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    @property
    def directory(self) -> Path:
        path = settings.data_dir / "learning" / "models"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _path(self, model_id: str) -> Path:
        return self.directory / f"{model_id}.json"

    # -- writing --------------------------------------------------------
    def save(self, record: ModelRecord) -> ModelRecord:
        with self._lock:
            self._path(record.model_id).write_text(
                json.dumps(record.to_dict(include_artifact=True), indent=2, default=str),
                encoding="utf-8",
            )
        return record

    def validate(self, model_id: str) -> tuple[bool, GateResult]:
        """Run the gate and move the record to VALIDATED or REJECTED."""
        record = self.get(model_id)
        if record is None:
            raise KeyError(model_id)
        result = gate(record)
        record.state = ModelState.VALIDATED if result.passed else ModelState.REJECTED
        record.notes = "; ".join(result.reasons)[:400]
        self.save(record)
        return result.passed, result

    def activate(self, model_id: str) -> ModelRecord:
        """Deploy a validated model. Refuses anything else."""
        record = self.get(model_id)
        if record is None:
            raise KeyError(model_id)
        if record.state is ModelState.ACTIVE:
            return record
        if record.state is not ModelState.VALIDATED:
            raise PermissionError(
                f"'{record.name}' {record.model_id} is {record.state.value}; only a "
                "validated model can be activated"
            )

        with self._lock:
            previous = self.active(record.name)
            if previous is not None and previous.model_id != record.model_id:
                previous.state = ModelState.SUPERSEDED
                previous.superseded_by = record.model_id
                self.save(previous)
            record.state = ModelState.ACTIVE
            record.activated_at = _now()
            self.save(record)
        log.info("activated model %s (%s)", record.name, record.model_id)
        return record

    def rollback(self, name: str) -> ModelRecord | None:
        """Restore the version that was active before the current one.

        Returns the restored record, or None when there is nothing to go back
        to — in which case the current model is *deactivated* rather than left
        running, because a rollback that silently keeps the bad model is worse
        than one that fails.
        """
        with self._lock:
            current = self.active(name)
            if current is None:
                return None

            previous = next(
                (
                    r
                    for r in sorted(
                        self.versions(name), key=lambda r: r.trained_at, reverse=True
                    )
                    if r.superseded_by == current.model_id
                ),
                None,
            )

            current.state = ModelState.ROLLED_BACK
            self.save(current)

            if previous is None:
                log.warning("rolled back %s with no previous version to restore", name)
                return None

            previous.state = ModelState.ACTIVE
            previous.superseded_by = ""
            previous.activated_at = _now()
            self.save(previous)
            log.info("rolled %s back to %s", name, previous.model_id)
            return previous

    # -- reading --------------------------------------------------------
    def get(self, model_id: str) -> ModelRecord | None:
        path = self._path(model_id)
        if not path.is_file():
            return None
        try:
            return ModelRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            log.warning("could not read model %s: %s", model_id, exc)
            return None

    def all(self) -> list[ModelRecord]:
        records: list[ModelRecord] = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                records.append(
                    ModelRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
                )
            except (OSError, json.JSONDecodeError, ValueError):
                continue
        return records

    def versions(self, name: str) -> list[ModelRecord]:
        return [r for r in self.all() if r.name == name]

    def active(self, name: str) -> ModelRecord | None:
        return next(
            (r for r in self.versions(name) if r.state is ModelState.ACTIVE), None
        )

    def catalogue(self) -> list[dict[str, Any]]:
        return [
            r.to_dict()
            for r in sorted(self.all(), key=lambda r: (r.name, r.trained_at), reverse=True)
        ]

    def next_version(self, name: str) -> str:
        existing = [int(r.version) for r in self.versions(name) if r.version.isdigit()]
        return str(max(existing) + 1) if existing else "1"

    def clear(self) -> None:
        """Delete every record. Tests only — this destroys deployment history."""
        with self._lock:
            for path in self.directory.glob("*.json"):
                try:
                    path.unlink()
                except OSError:
                    pass


store = ModelStore()
