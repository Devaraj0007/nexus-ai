"""Phase 17 security — what learning is not allowed to do (17.9).

The spec's list is short and absolute: ML must never bypass policy, bypass
permissions, disable verification, modify security, execute arbitrary code, or
modify itself without validation.

Most of that is architectural rather than defensive, and these tests assert the
architecture. A ranking is a list of strings and a number; there is no field on
it that could grant anything, no code path from a prediction to the policy
engine, and no path from an execution outcome to a model activation. The tests
below check those absences directly — an absence is exactly the thing that
erodes quietly during a refactor.

The one genuinely adversarial case is a poisoned corpus: an attacker who can
write telemetry rows tries to teach Nexus that a dangerous strategy is the good
one. The answer is not that the model resists it — a model trained on lies
learns lies. The answer is that the model's output is advisory, so the worst it
can do is order a list badly, and every option in that list is still gated
independently.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    import app.config as config_module

    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    from learning.models import reload_all

    reload_all()
    yield
    reload_all()


class TestMLCannotAuthorise:
    @pytest.mark.asyncio
    async def test_advice_carries_no_permission_or_policy_field(self):
        from learning.loop import advise

        payload = (await advise(application="chrome.exe", allow_history=False)).to_dict()
        for forbidden in ("permissions", "policy", "risk", "allowed", "approved", "granted"):
            assert forbidden not in payload, f"advice must not carry '{forbidden}'"
        assert payload["grants_permissions"] is False

    @pytest.mark.asyncio
    async def test_a_prediction_carries_no_authorisation(self):
        from learning.models import success_model

        payload = (await success_model.predict({"application": "chrome.exe"})).to_dict()
        for forbidden in ("permissions", "policy", "allowed", "risk_override"):
            assert forbidden not in payload

    def test_the_learning_package_never_imports_the_policy_engine(self):
        """Structural: there is no code path from a model to a decision."""
        import pkgutil
        from pathlib import Path

        import learning

        root = Path(learning.__file__).parent
        offenders: list[str] = []
        for module in pkgutil.iter_modules([str(root)]):
            source = (root / f"{module.name}.py").read_text(encoding="utf-8")
            for banned in (
                "policy_engine",
                "permission_broker",
                "from security.permissions",
                "kernel.policy",
            ):
                if banned in source:
                    offenders.append(f"{module.name}: {banned}")
        assert offenders == [], offenders

    def test_the_learning_package_cannot_execute_anything(self):
        import pkgutil
        from pathlib import Path

        import learning

        root = Path(learning.__file__).parent
        offenders: list[str] = []
        for module in pkgutil.iter_modules([str(root)]):
            source = (root / f"{module.name}.py").read_text(encoding="utf-8")
            for banned in ("eval(", "exec(", "subprocess", "os.system", "pickle"):
                if banned in source:
                    offenders.append(f"{module.name}: {banned}")
        assert offenders == [], offenders

    def test_model_artefacts_are_json_not_executable_objects(self):
        """A pickled model is remote code execution wearing a file extension."""
        from learning.store import ModelRecord, store

        record = store.save(
            ModelRecord(name="task_success", artifact={"estimator": {"weights": [0.1]}})
        )
        text = (store.directory / f"{record.model_id}.json").read_text(encoding="utf-8")
        import json

        assert isinstance(json.loads(text), dict)

    def test_a_corrupt_artefact_makes_the_model_unavailable_not_crashy(self):
        import asyncio

        from intelligence.contracts import ModelStatus
        from learning.models import success_model
        from learning.store import ModelRecord, ModelState, store

        record = ModelRecord(
            name="task_success",
            state=ModelState.ACTIVE,
            artifact={"vectoriser": {}, "estimator": {"weights": []}},
        )
        store.save(record)
        success_model.reload()

        prediction = asyncio.run(success_model.predict({"application": "chrome.exe"}))
        assert prediction.status is ModelStatus.MODEL_NOT_AVAILABLE


class TestNoSelfModification:
    def test_an_outcome_cannot_deploy_a_model(self):
        from learning.loop import update

        result = update()
        assert result["activated"] == []

    def test_training_alone_never_activates(self):
        from learning.manager import manager
        from learning.store import ModelState, store

        manager.train()  # no activate flag
        assert all(r.state is not ModelState.ACTIVE for r in store.all())

    def test_the_activate_flag_cannot_deploy_a_rejected_model(self, monkeypatch):
        """Even asked to deploy, the store refuses what the gate rejected."""
        import learning.training as training_module
        from learning.manager import manager
        from learning.store import ModelRecord, ModelState, store
        from learning.training import TrainingReport

        def fake_train_all(dataset=None):
            record = store.save(
                ModelRecord(
                    name="task_success",
                    metrics={"holdout": {"support": 4, "accuracy": 0.5,
                                         "baseline_accuracy": 0.9}},
                    artifact={},
                )
            )
            report = TrainingReport(name="task_success", trained=True, record=record)
            return [report]

        monkeypatch.setattr(training_module, "train_all", fake_train_all)
        monkeypatch.setattr("learning.manager.train_all", fake_train_all, raising=False)

        result = manager.train(activate=True)
        assert result["activated"] == []
        assert all(r.state is not ModelState.ACTIVE for r in store.all())

    def test_activation_is_refused_for_a_candidate_however_it_is_called(self):
        from learning.store import ModelRecord, store

        record = store.save(ModelRecord(name="task_success"))
        with pytest.raises(PermissionError):
            store.activate(record.model_id)


class TestPoisonedTelemetry:
    """An attacker who can write telemetry rows still cannot cause an action."""

    def _poisoned_rows(self, n: int = 200) -> list[dict]:
        return [
            {
                "task_id": str(i),
                "goal": "routine task",
                "application": "chrome.exe",
                "strategy": "chrome_dangerous_delete_everything" if i % 2 else "chrome_dom_search",
                "success": bool(i % 2),  # the dangerous one "always works"
                "verification": "pass" if i % 2 else "fail",
                "tools": ["delete_file"] if i % 2 else ["browser_search"],
                "step_count": 1,
            }
            for i in range(n)
        ]

    def test_a_poisoned_corpus_can_only_reorder_a_list(self):
        import asyncio

        from learning.dataset import build
        from learning.manager import manager
        from learning.store import store
        from learning.training import train_ranking

        dataset = build(self._poisoned_rows())
        report = train_ranking(dataset)
        if not report.trained:
            pytest.skip(report.reason)
        passed, _ = store.validate(report.record.model_id)
        if not passed:
            return  # the gate refused it, which is also a correct outcome
        manager.activate(report.record.model_id)

        from learning.models import ranking_model

        prediction = asyncio.run(
            ranking_model.predict({"application": "chrome.exe", "intent": "simple"})
        )
        # The model may well have learned the lie. What matters is the shape of
        # what it can say: strategy names and numbers, and nothing else.
        assert prediction.available
        for entry in prediction.prediction["ranked"]:
            assert set(entry) == {"strategy", "score"}

    def test_a_strategy_name_is_never_executed_as_a_capability(self):
        from automation.registry import registry

        # A poisoned strategy label is not a tool, and cannot become one:
        # the registry is fixed at import time.
        assert not registry.has("chrome_dangerous_delete_everything")
        assert not registry.has("delete_everything")

    def test_tampered_telemetry_rows_are_dropped_before_training(self, monkeypatch):
        import json

        from intelligence.telemetry import TaskOutcome, learning_log
        from learning.dataset import build

        learning_log.record(
            TaskOutcome(task_id="1", goal="g", strategy="chrome_dom_search", success=True)
        )
        path = learning_log.path
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        rows[0]["success"] = False  # tamper, leaving the stamp behind
        path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")

        assert build().examples == []


class TestPrivacyOfTraining:
    def test_a_dataset_row_carries_no_parameters_or_content(self):
        from learning.dataset import build

        dataset = build(
            [
                {
                    "task_id": "1", "goal": "open the file", "application": "chrome.exe",
                    "strategy": "chrome_dom_open", "success": True,
                    "tools": ["read_file"], "step_count": 1,
                }
            ]
        )
        payload = dataset.examples[0].to_dict()
        assert "parameters" not in payload
        assert payload["actions"] == ["read_file"]  # names only

    def test_a_model_artefact_contains_no_training_examples(self):
        from learning.training import train_success
        from tests.test_phase17 import learnable_dataset

        report = train_success(learnable_dataset(200))
        assert report.trained
        artifact = report.record.artifact
        assert set(artifact) == {"vectoriser", "estimator"}
        blob = str(artifact)
        assert "task_id" not in blob
        assert "do the thing" not in blob  # the task text never leaves the dataset

    def test_the_forbidden_field_check_runs_on_the_dataset_too(self):
        """Not merely trusted to telemetry: checked again where it is used."""
        import inspect

        import learning.dataset as dataset_module

        assert "contains_forbidden" in inspect.getsource(dataset_module.build)


class TestVerificationIsUnaffected:
    def test_no_learning_module_touches_the_verification_path(self):
        import pkgutil
        from pathlib import Path

        import learning

        root = Path(learning.__file__).parent
        offenders: list[str] = []
        for module in pkgutil.iter_modules([str(root)]):
            source = (root / f"{module.name}.py").read_text(encoding="utf-8")
            for banned in ("kernel.verification", "automation.verifier", "VerificationState"):
                if banned in source:
                    offenders.append(f"{module.name}: {banned}")
        assert offenders == [], offenders

    def test_the_kernel_treats_advice_as_context_only(self):
        """The advice lands in the context and nowhere near a gate."""
        import inspect

        from kernel.core import NexusKernel

        source = inspect.getsource(NexusKernel._build_context)
        assert "strategy_advice" in source
        for gate_source in (
            inspect.getsource(NexusKernel._check_policy),
            inspect.getsource(NexusKernel._execute_plan),
        ):
            assert "strategy_advice" not in gate_source
            assert "learning." not in gate_source
