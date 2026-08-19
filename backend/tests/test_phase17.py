"""Phase 17 — adaptive machine learning and strategy learning.

Everything here trains real models. The estimators are the ones that ship, the
gradient descent is real, and the metrics are computed from held-out data by
the code that computes them in production.

What the tests *do* substitute is the corpus: most use a synthetic dataset with
a known structure, because an assertion like "the model learns that strategy A
beats strategy B" needs a dataset where that is true by construction. One test
fits on a deliberately unlearnable dataset and asserts the validation gate
rejects the result — a suite that only ever shows the model succeeding proves
nothing about the gate.

Every test repoints `app.config.DATA_DIR`. Model records and the telemetry log
live under the data directory, and a test that trains against the real one
would both read the operator's history and write into it.
"""

from __future__ import annotations

import random

import pytest

from learning.dataset import Dataset, TrainingExample
from learning.labels import FailureMode


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Every store under this test's own directory."""
    import app.config as config_module

    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    from learning.models import reload_all

    reload_all()
    yield
    reload_all()


def example(
    *,
    application: str = "chrome.exe",
    strategy: str = "chrome_dom_search",
    success: bool = True,
    intent: str = "simple",
    environment: str = "agent",
    device: str = "local",
    actions: list[str] | None = None,
    step_count: int = 2,
    verification: str = "pass",
    failure_mode: FailureMode = FailureMode.NONE,
    duration_ms: int = 1200,
) -> TrainingExample:
    return TrainingExample(
        task_id=f"t{random.randint(1, 1_000_000)}",
        task="do the thing",
        intent=intent,
        application=application,
        device=device,
        environment=environment,
        strategy=strategy,
        actions=actions if actions is not None else ["browser_search"],
        step_count=step_count,
        duration_ms=duration_ms,
        success=success,
        verification=verification,
        failure_mode=failure_mode,
    )


def learnable_dataset(n: int = 240) -> Dataset:
    """A corpus where `dom` works in Chrome and `vision` does not.

    Deliberately not separable: each strategy has a 10% exception rate, so a
    model that reaches 100% has memorised rather than learned, and the metrics
    would show it.
    """
    rng = random.Random(17)
    examples: list[TrainingExample] = []
    for i in range(n):
        good = i % 2 == 0
        strategy = "chrome_dom_search" if good else "chrome_vision_search"
        outcome = good if rng.random() > 0.10 else not good
        examples.append(
            example(
                strategy=strategy,
                success=outcome,
                verification="pass" if outcome else "fail",
                failure_mode=FailureMode.NONE if outcome else FailureMode.TARGET_MISMATCH,
            )
        )
    return Dataset(
        examples=examples,
        version="ds-test-learnable",
        strategies=sorted({e.strategy for e in examples}),
        applications=["chrome.exe"],
    )


def noise_dataset(n: int = 200) -> Dataset:
    """A corpus with no signal at all: the outcome is a coin flip."""
    rng = random.Random(4)
    examples = [
        example(
            strategy=f"chrome_{'dom' if i % 2 else 'vision'}_search",
            success=rng.random() > 0.5,
        )
        for i in range(n)
    ]
    return Dataset(examples=examples, version="ds-test-noise", applications=["chrome.exe"])


# ---------------------------------------------------------------------------
# 17.1 the training dataset
# ---------------------------------------------------------------------------


class TestDataset:
    def test_an_example_carries_everything_the_spec_names(self):
        payload = example().to_dict()
        for field in (
            "task", "intent", "application", "device", "environment",
            "available_strategies", "strategy", "actions", "duration_ms",
            "success", "failure_mode", "verification", "recovery_attempts",
        ):
            assert field in payload, f"{field} missing from the training example"

    def test_rows_are_built_from_telemetry_with_a_content_version(self):
        from learning.dataset import build

        rows = [
            {
                "task_id": "1", "goal": "open chrome", "application": "chrome.exe",
                "strategy": "chrome_dom_open", "success": True, "verification": "pass",
                "tools": ["open_application"], "step_count": 1,
                "timings": {"total_ms": 900},
            }
        ]
        dataset = build(rows)
        assert len(dataset) == 1
        assert dataset.version.startswith("ds-")
        assert dataset.examples[0].application == "chrome.exe"

    def test_the_version_is_a_function_of_the_data(self):
        from learning.dataset import build

        row = {
            "task_id": "1", "goal": "g", "application": "a", "strategy": "s",
            "success": True, "verification": "pass",
        }
        assert build([row]).version == build([dict(row)]).version
        assert build([row]).version != build([{**row, "success": False}]).version

    def test_a_row_with_a_forbidden_field_is_rejected_not_cleaned(self):
        from learning.dataset import build

        dataset = build(
            [
                {
                    "task_id": "1", "goal": "g", "application": "a", "strategy": "s",
                    "success": True, "password": "hunter2",
                }
            ]
        )
        assert len(dataset) == 0
        assert dataset.rejected_reasons["forbidden_field"] == 1

    def test_a_row_with_no_strategy_cannot_teach_anything_about_strategies(self):
        from learning.dataset import build

        dataset = build([{"task_id": "1", "goal": "g", "success": True, "strategy": ""}])
        assert len(dataset) == 0
        assert dataset.rejected_reasons["no_strategy"] == 1

    def test_no_example_carries_a_secret_shaped_field(self):
        from intelligence.telemetry import contains_forbidden

        for payload in (e.to_dict() for e in learnable_dataset(20).examples):
            assert contains_forbidden(payload) == []

    def test_the_split_is_deterministic_and_disjoint(self):
        dataset = learnable_dataset(100)
        train_a, test_a = dataset.split()
        train_b, test_b = dataset.split()
        assert [e.task_id for e in train_a.examples] == [e.task_id for e in train_b.examples]
        assert set(e.task_id for e in train_a.examples).isdisjoint(
            e.task_id for e in test_a.examples
        )
        assert len(train_a) + len(test_a) == len(dataset)

    def test_a_small_dataset_says_it_is_too_small(self):
        dataset = Dataset(examples=[example() for _ in range(5)])
        ok, reason = dataset.trainable()
        assert not ok and "at least" in reason

    def test_a_one_sided_dataset_is_not_trainable_however_large(self):
        dataset = Dataset(examples=[example(success=True) for _ in range(300)])
        ok, reason = dataset.trainable(binary=True)
        assert not ok and "minority" in reason

    def test_available_strategies_are_reconstructed_from_the_corpus(self):
        from learning.dataset import build

        rows = [
            {
                "task_id": str(i), "goal": "g", "application": "chrome.exe",
                "strategy": "chrome_dom_search" if i % 2 else "chrome_vision_search",
                "success": True,
            }
            for i in range(20)
        ]
        dataset = build(rows)
        assert set(dataset.examples[0].available_strategies) == {
            "chrome_dom_search",
            "chrome_vision_search",
        }


class TestLabels:
    def test_a_recorded_error_code_names_the_failure_mode(self):
        from learning.labels import from_error_code

        assert from_error_code("RUNTIME_EXCEEDED") is FailureMode.TIMEOUT
        assert from_error_code("VERIFICATION_FAILED") is FailureMode.VERIFICATION_FAILURE
        assert from_error_code("PERMISSION_DENIED") is FailureMode.PERMISSION_DENIED
        assert from_error_code("") is FailureMode.UNKNOWN

    def test_an_underivable_failure_stays_unknown_rather_than_guessed(self):
        from learning.labels import derive

        assert derive({"success": False, "verification": "uncertain"}) is FailureMode.UNKNOWN

    def test_a_success_has_no_failure_mode(self):
        from learning.labels import derive

        assert derive({"success": True}) is FailureMode.NONE

    def test_decisions_are_never_trainable_as_failures(self):
        from learning.labels import DECISION_MODES, trainable

        for mode in DECISION_MODES:
            assert not trainable(mode), f"{mode} must not be a failure the model learns"


# ---------------------------------------------------------------------------
# 17.2 / 17.3 the models
# ---------------------------------------------------------------------------


class TestAlgorithms:
    def test_logistic_regression_learns_a_real_boundary(self):
        from learning.algorithms import LogisticRegression

        rng = random.Random(1)
        X, y = [], []
        for _ in range(400):
            a = rng.gauss(0, 1)
            X.append([a, rng.gauss(0, 1), 1.0])
            y.append(1 if a > 0 else 0)
        model = LogisticRegression().fit(X, y)
        assert model.fitted
        predictions = model.predict(X)
        accuracy = sum(int(p == t) for p, t in zip(predictions, y)) / len(y)
        assert accuracy > 0.9, accuracy

    def test_an_unfitted_model_refuses_to_predict(self):
        from learning.algorithms import LogisticRegression

        with pytest.raises(RuntimeError):
            LogisticRegression().predict_proba([[1.0, 1.0]])

    def test_a_width_mismatch_is_an_error_not_a_wrong_answer(self):
        from learning.algorithms import LogisticRegression

        model = LogisticRegression().fit([[1.0, 1.0], [0.0, 1.0]], [1, 0])
        with pytest.raises(ValueError):
            model.predict_proba([[1.0, 1.0, 1.0]])

    def test_softmax_learns_several_classes(self):
        from learning.algorithms import SoftmaxRegression

        X, y = [], []
        for i in range(300):
            bucket = i % 3
            X.append([1.0 if bucket == j else 0.0 for j in range(3)] + [1.0])
            y.append(f"class{bucket}")
        model = SoftmaxRegression().fit(X, y)
        assert model.classes == ["class0", "class1", "class2"]
        assert model.predict(X[:3]) == ["class0", "class1", "class2"]

    def test_round_tripping_a_model_preserves_its_predictions(self):
        from learning.algorithms import LogisticRegression

        model = LogisticRegression().fit([[1.0, 1.0], [0.0, 1.0], [2.0, 1.0]], [1, 0, 1])
        restored = LogisticRegression.from_dict(model.to_dict())
        assert restored.predict_proba([[1.5, 1.0]]) == model.predict_proba([[1.5, 1.0]])


class TestFeatures:
    def test_only_pre_execution_signals_are_features(self):
        """Anything measured during or after the run would be leakage."""
        from learning.features import Vectoriser

        vectoriser = Vectoriser.fit(learnable_dataset(80))
        for leaky in ("duration_ms", "recovery_attempts", "ai_calls", "failed_count"):
            assert not any(name.startswith(leaky) for name in vectoriser.names), (
                f"{leaky} is measured after the task runs and cannot be a feature"
            )

    def test_an_unseen_category_lands_in_its_own_column(self):
        from learning.features import UNSEEN, Vectoriser

        vectoriser = Vectoriser.fit(learnable_dataset(80))
        assert any(name.endswith(f"={UNSEEN}") for name in vectoriser.names)
        assert vectoriser.unfamiliar(example(application="obscure.exe")) == ["application"]

    def test_the_vector_width_matches_the_fitted_names(self):
        from learning.features import Vectoriser

        vectoriser = Vectoriser.fit(learnable_dataset(80))
        assert len(vectoriser.transform(example())) == vectoriser.width

    def test_pair_transform_changes_only_the_strategy(self):
        from learning.features import Vectoriser

        vectoriser = Vectoriser.fit(learnable_dataset(80))
        base = vectoriser.transform(example(strategy="chrome_dom_search"))
        paired = vectoriser.transform_pair(example(strategy="chrome_dom_search"), "chrome_vision_search")
        differences = [i for i, (a, b) in enumerate(zip(base, paired)) if a != b]
        assert differences and all(
            vectoriser.names[i].startswith("strategy=") for i in differences
        )

    def test_a_round_tripped_vectoriser_produces_the_same_vector(self):
        from learning.features import Vectoriser

        vectoriser = Vectoriser.fit(learnable_dataset(80))
        restored = Vectoriser.from_dict(vectoriser.to_dict())
        assert restored.transform(example()) == vectoriser.transform(example())


class TestTraining:
    def test_the_success_model_beats_the_baseline_on_learnable_data(self):
        from learning.training import train_success

        report = train_success(learnable_dataset(300))
        assert report.trained, report.reason
        holdout = report.metrics["holdout"]
        assert holdout["support"] > 0
        assert holdout["accuracy"] > holdout["baseline_accuracy"]
        # Precision and recall are reported, not just accuracy.
        assert holdout["precision"] is not None and holdout["recall"] is not None

    def test_a_model_fitted_on_noise_does_not_pass_the_gate(self):
        from learning.store import gate
        from learning.training import train_success

        report = train_success(noise_dataset(240))
        assert report.trained, report.reason
        result = gate(report.record)
        assert not result.passed
        assert result.reasons

    def test_ranking_learns_which_strategy_works(self):
        import asyncio

        from learning.manager import manager
        from learning.models import ranking_model
        from learning.store import store
        from learning.training import train_ranking

        report = train_ranking(learnable_dataset(320))
        assert report.trained, report.reason
        passed, _ = store.validate(report.record.model_id)
        assert passed
        manager.activate(report.record.model_id)

        prediction = asyncio.run(
            ranking_model.predict(
                {
                    "application": "chrome.exe",
                    "intent": "simple",
                    "candidates": ["chrome_dom_search", "chrome_vision_search"],
                }
            )
        )
        assert prediction.available
        assert prediction.prediction["best"] == "chrome_dom_search"
        ranked = prediction.prediction["ranked"]
        assert ranked[0]["score"] > ranked[1]["score"]

    def test_ranking_only_learns_where_a_choice_existed(self):
        from learning.training import train_ranking

        single = Dataset(
            examples=[example(strategy="chrome_dom_search") for _ in range(100)]
            + [example(strategy="chrome_dom_search", success=False) for _ in range(40)],
            version="ds-single",
        )
        report = train_ranking(single)
        assert not report.trained
        assert "more than one observed strategy" in report.reason

    def test_the_failure_model_needs_labelled_failures(self):
        from learning.training import train_failure

        report = train_failure(learnable_dataset(120))
        assert not report.trained
        assert "failure" in report.reason

    def test_the_failure_model_trains_when_modes_are_present(self):
        from learning.training import train_failure

        modes = [
            FailureMode.TIMEOUT,
            FailureMode.VERIFICATION_FAILURE,
            FailureMode.APPLICATION_FAILURE,
        ]
        examples = []
        for i in range(150):
            mode = modes[i % 3]
            examples.append(
                example(
                    success=False,
                    verification="fail",
                    failure_mode=mode,
                    strategy=f"chrome_{mode.value}_x",
                )
            )
        report = train_failure(Dataset(examples=examples, version="ds-failures"))
        assert report.trained, report.reason
        assert len(report.metrics["classes"]) == 3
        assert report.metrics["holdout"]["macro_f1"] is not None


class TestModels:
    def test_an_untrained_model_says_model_not_available(self):
        import asyncio

        from intelligence.contracts import ModelStatus
        from learning.models import failure_model, ranking_model, success_model

        for model in (success_model, ranking_model, failure_model):
            prediction = asyncio.run(model.predict({"application": "chrome.exe"}))
            assert prediction.status is ModelStatus.MODEL_NOT_AVAILABLE
            assert prediction.confidence is None
            assert prediction.reason

    def test_the_trained_models_take_the_phase_11_slots(self):
        from intelligence.contracts import registry
        from learning.models import install, ranking_model, success_model

        install()
        assert registry.get("task_success") is success_model
        assert registry.get("strategy_ranking") is ranking_model

    def test_confidence_falls_when_the_context_is_unfamiliar(self):
        import asyncio

        from learning.manager import manager
        from learning.models import success_model
        from learning.store import store
        from learning.training import train_success

        report = train_success(learnable_dataset(320))
        store.validate(report.record.model_id)
        manager.activate(report.record.model_id)

        familiar = asyncio.run(
            success_model.predict(
                {"application": "chrome.exe", "strategy": "chrome_dom_search"}
            )
        )
        unfamiliar = asyncio.run(
            success_model.predict(
                {"application": "mystery.exe", "strategy": "mystery_unknown_thing"}
            )
        )
        assert familiar.available and unfamiliar.available
        assert unfamiliar.confidence < familiar.confidence
        assert unfamiliar.prediction["unfamiliar"]

    def test_confidence_is_not_the_predicted_probability(self):
        import asyncio

        from learning.manager import manager
        from learning.models import success_model
        from learning.store import store
        from learning.training import train_success

        report = train_success(learnable_dataset(320))
        store.validate(report.record.model_id)
        manager.activate(report.record.model_id)

        prediction = asyncio.run(
            success_model.predict(
                {"application": "chrome.exe", "strategy": "chrome_dom_search"}
            )
        )
        assert prediction.prediction["success_probability"] != prediction.confidence


# ---------------------------------------------------------------------------
# 17.6 versioning and deployment
# ---------------------------------------------------------------------------


class TestVersioning:
    def _candidate(self, accuracy=0.9, baseline=0.6, support=100, recall=0.8):
        from learning.store import ModelRecord, store

        return store.save(
            ModelRecord(
                name="task_success",
                version=store.next_version("task_success"),
                dataset_version="ds-test",
                algorithm="logistic_regression",
                metrics={
                    "holdout": {
                        "support": support,
                        "accuracy": accuracy,
                        "baseline_accuracy": baseline,
                        "recall": recall,
                    }
                },
                artifact={"vectoriser": {}, "estimator": {}},
            )
        )

    def test_a_record_tracks_everything_the_spec_names(self):
        record = self._candidate()
        payload = record.to_dict()
        for field in (
            "model_id", "version", "dataset_version", "trained_at", "metrics", "state"
        ):
            assert field in payload

    def test_a_candidate_cannot_be_activated(self):
        from learning.store import ModelState, store

        record = self._candidate()
        assert record.state is ModelState.CANDIDATE
        with pytest.raises(PermissionError):
            store.activate(record.model_id)

    def test_validation_is_computed_from_the_metrics(self):
        from learning.store import store

        good = self._candidate(accuracy=0.9, baseline=0.6)
        passed, _ = store.validate(good.model_id)
        assert passed

        weak = self._candidate(accuracy=0.605, baseline=0.6)
        passed, result = store.validate(weak.model_id)
        assert not passed and any("baseline" in r for r in result.reasons)

    def test_a_model_that_never_predicts_the_minority_class_is_rejected(self):
        from learning.store import store

        record = self._candidate(accuracy=0.9, baseline=0.6, recall=0.0)
        passed, result = store.validate(record.model_id)
        assert not passed and any("not usefully predicting" in r for r in result.reasons)

    def test_too_few_held_out_examples_is_refused(self):
        from learning.store import store

        record = self._candidate(support=5)
        passed, result = store.validate(record.model_id)
        assert not passed and any("held-out" in r for r in result.reasons)

    def test_activating_supersedes_the_previous_version(self):
        from learning.store import ModelState, store

        first = self._candidate()
        store.validate(first.model_id)
        store.activate(first.model_id)

        second = self._candidate(accuracy=0.95)
        store.validate(second.model_id)
        store.activate(second.model_id)

        assert store.active("task_success").model_id == second.model_id
        assert store.get(first.model_id).state is ModelState.SUPERSEDED
        assert store.get(first.model_id).superseded_by == second.model_id

    def test_rollback_restores_the_previous_version(self):
        from learning.store import ModelState, store

        first = self._candidate()
        store.validate(first.model_id)
        store.activate(first.model_id)
        second = self._candidate(accuracy=0.95)
        store.validate(second.model_id)
        store.activate(second.model_id)

        restored = store.rollback("task_success")
        assert restored is not None and restored.model_id == first.model_id
        assert store.active("task_success").model_id == first.model_id
        assert store.get(second.model_id).state is ModelState.ROLLED_BACK

    def test_rolling_back_the_first_version_deactivates_rather_than_keeps_it(self):
        from learning.store import store

        only = self._candidate()
        store.validate(only.model_id)
        store.activate(only.model_id)

        assert store.rollback("task_success") is None
        assert store.active("task_success") is None


# ---------------------------------------------------------------------------
# 17.7 evaluation
# ---------------------------------------------------------------------------


class TestEvaluation:
    def test_binary_metrics_are_computed_correctly(self):
        from learning.evaluation import evaluate_binary

        metrics = evaluate_binary([0.9, 0.8, 0.2, 0.1], [1, 0, 1, 0])
        assert metrics.true_positives == 1
        assert metrics.false_positives == 1
        assert metrics.false_negatives == 1
        assert metrics.true_negatives == 1
        assert metrics.accuracy == 0.5
        assert metrics.precision == 0.5
        assert metrics.recall == 0.5

    def test_an_undefined_precision_is_none_not_zero(self):
        from learning.evaluation import evaluate_binary

        metrics = evaluate_binary([0.1, 0.2], [1, 0])
        assert metrics.precision is None

    def test_the_majority_baseline_is_always_reported(self):
        from learning.evaluation import evaluate_binary

        # A model that always says "yes" on a 90%-positive set: 0.9 accuracy,
        # exactly the baseline, and no better than it.
        metrics = evaluate_binary([0.9] * 10, [1] * 9 + [0])
        assert metrics.baseline_accuracy == 0.9
        assert metrics.accuracy == 0.9
        assert metrics.to_dict()["beats_baseline"] is False

    def test_multiclass_reports_per_class_support(self):
        from learning.evaluation import evaluate_multiclass

        metrics = evaluate_multiclass(["a", "b", "a"], ["a", "b", "b"])
        assert metrics.support == 3
        assert metrics.per_class["a"]["support"] == 1
        assert metrics.per_class["b"]["support"] == 2
        assert metrics.macro_f1 is not None

    def test_a_policy_comparison_without_support_claims_nothing(self):
        from learning.evaluation import compare_policies

        small = Dataset(examples=[example() for _ in range(4)])
        comparison = compare_policies(small, lambda e: e.strategy, lambda e: e.strategy)
        assert not comparison.comparable
        assert comparison.to_dict()["improvement_claimed"] is False

    def test_ml_selection_is_compared_against_the_baseline_policy(self):
        from learning.evaluation import baseline_policy, compare_policies

        dataset = learnable_dataset(320)
        train, test = dataset.split()
        baseline = baseline_policy(train)
        comparison = compare_policies(test, baseline, lambda e: "chrome_dom_search")
        assert comparison.comparable
        assert comparison.ml_success_rate is not None
        assert comparison.baseline_support >= 10

    def test_no_improvement_is_reported_as_no_improvement(self):
        from learning.evaluation import baseline_policy, compare_policies

        dataset = learnable_dataset(320)
        train, test = dataset.split()
        baseline = baseline_policy(train)
        comparison = compare_policies(test, baseline, baseline)
        assert comparison.difference == 0.0
        assert comparison.to_dict()["improvement_claimed"] is False


# ---------------------------------------------------------------------------
# 17.5 the loop, 17.8 application learning
# ---------------------------------------------------------------------------


class TestLearningLoop:
    @pytest.mark.asyncio
    async def test_advice_degrades_honestly_with_no_model_and_no_history(self):
        from learning.loop import AdviceSource, advise

        advice = await advise(application="nothing.exe", allow_history=False)
        assert advice.source is AdviceSource.NONE
        assert advice.strategies == []
        assert advice.confidence is None
        assert advice.reason

    @pytest.mark.asyncio
    async def test_advice_uses_the_model_once_one_is_deployed(self):
        from learning.loop import AdviceSource, advise
        from learning.manager import manager
        from learning.store import store
        from learning.training import train_ranking

        report = train_ranking(learnable_dataset(400))
        store.validate(report.record.model_id)
        manager.activate(report.record.model_id)

        advice = await advise(
            application="chrome.exe",
            candidates=["chrome_dom_search", "chrome_vision_search"],
            allow_history=False,
        )
        assert advice.source is AdviceSource.ML
        assert advice.best == "chrome_dom_search"
        assert advice.confidence is not None

    @pytest.mark.asyncio
    async def test_advice_never_grants_anything(self):
        from learning.loop import advise

        payload = (await advise(application="chrome.exe", allow_history=False)).to_dict()
        assert payload["advisory"] is True
        assert payload["grants_permissions"] is False
        assert "permissions" not in payload

    def test_updating_produces_candidates_and_activates_nothing(self, monkeypatch):
        from learning.loop import update

        result = update()
        assert result["activated"] == []
        assert "candidates" in result["note"]


class TestApplicationLearning:
    def test_a_strategy_below_the_sample_floor_has_no_success_rate(self):
        from learning.applications import StrategyStats

        stats = StrategyStats(strategy="s", attempts=2, successes=2)
        assert stats.success_rate is None
        assert stats.to_dict()["sufficient_sample"] is False

    def test_measurement_counts_what_happened(self):
        from learning.applications import measure

        dataset = learnable_dataset(200)
        learned = measure(dataset)
        entry = learned["chrome.exe"]
        assert entry.attempts == 200
        best = entry.ranked()[0]
        assert best.strategy == "chrome_dom_search"
        assert best.success_rate > 0.8

    def test_the_method_is_parsed_out_of_the_strategy_id(self):
        from learning.applications import _method_of

        assert _method_of("chrome_dom_search", "chrome.exe") == "dom"
        assert _method_of("notepad_keyboard_open", "notepad.exe") == "keyboard"
        assert _method_of("something_unparseable", "chrome.exe") == ""

    def test_profiles_are_reordered_only_on_a_real_margin(self):
        from intelligence.profiles import profiles
        from learning.applications import apply_to_profiles, measure

        examples = []
        for i in range(120):
            keyboard = i % 2 == 0
            examples.append(
                example(
                    application="notepad.exe",
                    strategy="notepad_keyboard_type" if keyboard else "notepad_mouse_type",
                    success=keyboard or i % 10 == 0,
                )
            )
        learned = measure(Dataset(examples=examples, version="ds-methods"))
        result = apply_to_profiles(learned, save=False)

        changed = {c["application"] for c in result["changed"]}
        profile = profiles.get("notepad.exe")
        if "notepad.exe" in changed:
            assert profile.action_methods[0].value == "keyboard"
            # The flag that distinguishes evidence from an assumption.
            assert profile.seeded is False
        else:
            assert any("margin" in u["reason"] or "already preferred" in u["reason"]
                       for u in result["unchanged"])

    def test_a_measurement_is_attached_even_when_nothing_is_reordered(self):
        from intelligence.profiles import profiles
        from learning.applications import apply_to_profiles, measure

        learned = measure(learnable_dataset(120))
        apply_to_profiles(learned, save=False)
        profile = profiles.get("chrome.exe")
        assert "learned" in profile.strategy_metadata
        assert profile.strategy_metadata["learned"]["attempts"] == 120


class TestManagerAndAPI:
    def test_status_reports_the_dataset_and_the_models(self):
        from learning.manager import manager

        status = manager.status()
        assert "dataset" in status and "models" in status and "active" in status
        assert all("status" in entry for entry in status["models"])

    def test_training_with_no_data_reports_why_rather_than_failing(self):
        from learning.manager import manager

        result = manager.train()
        assert result["activated"] == []
        assert all(not r["validated"] for r in result["reports"])
        assert all(r["gate"]["reasons"] for r in result["reports"])

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient

        from app.main import app

        return TestClient(app)

    def test_the_status_endpoint_answers(self, client):
        response = client.get("/api/learning/status")
        assert response.status_code == 200
        assert "dataset" in response.json()

    def test_activating_an_unvalidated_model_is_refused_by_the_api(self, client):
        from learning.store import ModelRecord, store

        record = store.save(ModelRecord(name="task_success", metrics={}, artifact={}))
        response = client.post(f"/api/learning/models/{record.model_id}/activate")
        assert response.status_code == 409

    def test_an_unknown_model_is_a_404(self, client):
        assert client.get("/api/learning/models/nope").status_code == 404

    def test_the_advice_endpoint_is_explicit_about_granting_nothing(self, client):
        body = client.post(
            "/api/learning/advise", json={"application": "chrome.exe"}
        ).json()
        assert body["grants_permissions"] is False
