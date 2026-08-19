"""Learning lifecycle (phase 17, steps 17.5, 17.6 and 17.9).

The one object that drives training, validation, deployment and rollback, and
the only place those four are sequenced. Everything it does is explicit: there
is no scheduler here, no background retraining, and no path from an execution
outcome to a deployed model.

`train` fits candidates and runs the validation gate on each. It activates
nothing unless a caller asks it to, and even then it can only activate models
the gate passed — `store.activate` raises on anything else, so the flag is a
convenience rather than an override.

`startup` installs the trained models into the phase 11 registry under the
names phase 11 declared, and reports which of them actually have an active
artefact. On a fresh installation that is none of them, and the report says so
rather than implying a model is running.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("nexus.learning")


class LearningManager:
    """Train, validate, deploy, roll back."""

    # -- inspection -----------------------------------------------------
    def status(self) -> dict[str, Any]:
        from intelligence.telemetry import learning_log
        from learning.dataset import build
        from learning.models import failure_model, ranking_model, success_model
        from learning.store import store

        dataset = build()
        return {
            "dataset": dataset.summary(),
            "telemetry": learning_log.stats(),
            "models": [m.info() for m in (success_model, ranking_model, failure_model)],
            "records": store.catalogue(),
            "active": {
                name: (record.model_id if record else "")
                for name, record in (
                    (n, store.active(n))
                    for n in ("task_success", "strategy_ranking", "failure_prediction")
                )
            },
        }

    # -- training -------------------------------------------------------
    def train(self, *, activate: bool = False) -> dict[str, Any]:
        """Build a dataset, fit every model, and run the validation gate.

        `activate=True` deploys the models that *passed*. It cannot deploy one
        that did not: the store refuses, by design, so this flag can never
        become a way to ship an unvalidated model.
        """
        from learning.dataset import build
        from learning.models import reload_all
        from learning.store import store
        from learning.training import train_all

        dataset = build()
        reports: list[dict[str, Any]] = []
        activated: list[str] = []

        for report in train_all(dataset):
            payload = report.to_dict()
            if report.trained and report.record is not None:
                passed, gate_result = store.validate(report.record.model_id)
                payload["validated"] = passed
                payload["gate"] = gate_result.to_dict()
                if passed and activate:
                    store.activate(report.record.model_id)
                    activated.append(report.record.model_id)
            else:
                payload["validated"] = False
                payload["gate"] = {
                    "passed": False,
                    "reasons": [report.reason or "the model was not trained"],
                }
            reports.append(payload)

        if activated:
            reload_all()

        return {
            "dataset_version": dataset.version,
            "dataset": dataset.summary(),
            "reports": reports,
            "activated": activated,
        }

    # -- deployment -----------------------------------------------------
    def activate(self, model_id: str) -> dict[str, Any]:
        """Deploy a validated model. Raises `PermissionError` for anything else."""
        from learning.models import reload_all
        from learning.store import store

        record = store.activate(model_id)
        reload_all()
        return record.to_dict()

    def rollback(self, name: str) -> dict[str, Any]:
        """Restore the previous version of a model, or deactivate it."""
        from learning.models import reload_all
        from learning.store import store

        restored = store.rollback(name)
        reload_all()
        if restored is None:
            return {
                "name": name,
                "restored": None,
                "detail": (
                    "there was no previous version, so the model was deactivated "
                    "rather than left running"
                ),
            }
        return {"name": name, "restored": restored.to_dict()}

    # -- application learning -------------------------------------------
    def learn_applications(self, *, apply: bool = False) -> dict[str, Any]:
        """Measure per-application strategy performance, optionally applying it."""
        from learning.applications import apply_to_profiles, report

        measured = report()
        if not apply:
            return {"applied": False, **measured}
        return {"applied": True, "result": apply_to_profiles(), **measured}

    # -- lifecycle ------------------------------------------------------
    def startup(self) -> dict[str, Any]:
        """Install the models and report what is actually deployed."""
        from learning.models import failure_model, install, ranking_model, reload_all, success_model

        install()
        reload_all()

        active = {
            model.name: model.available
            for model in (success_model, ranking_model, failure_model)
        }
        if not any(active.values()):
            log.info(
                "no trained models are active; ranking falls back to measured history"
            )
        return {
            "models": active,
            "trained": [name for name, ready in active.items() if ready],
        }


manager = LearningManager()
