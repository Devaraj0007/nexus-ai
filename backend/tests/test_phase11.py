"""Phase 11: intelligence contracts, confidence, profiles, learning telemetry.

The spec's two hard rules are what most of these tests defend:

    Never generate fake ML results.
    Do not pretend UNKNOWN means high confidence.
"""

from __future__ import annotations

import json

import pytest

import app.config as config_module
from intelligence.confidence import (
    ACT_THRESHOLD,
    UNKNOWN,
    Band,
    Confidence,
    ConfidenceReport,
    Stage,
    combine,
)
from intelligence.contracts import (
    FeatureSpec,
    MLModel,
    ModelRegistry,
    ModelStatus,
    Prediction,
    UntrainedModel,
    registry,
)
from intelligence.profiles import (
    ActionMethod,
    ApplicationProfile,
    DEFAULT_PROFILE,
    ObservationSource,
    ProfileRegistry,
    strategy_id,
)
from intelligence.telemetry import (
    LearningLog,
    StageTiming,
    TaskOutcome,
    contains_forbidden,
)


@pytest.fixture
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    return tmp_path


class TestPredictionContract:
    def test_unavailable_is_the_default_honest_answer(self):
        prediction = Prediction.unavailable("task_success")
        assert prediction.status is ModelStatus.MODEL_NOT_AVAILABLE
        assert not prediction.available
        assert prediction.confidence is None
        assert prediction.reason

    def test_a_ready_prediction_requires_a_value(self):
        """There is no way to return READY with nothing in it."""
        with pytest.raises(ValueError):
            Prediction.of("m", "1", {}, 0.9)

    def test_a_ready_prediction_carries_a_confidence(self):
        prediction = Prediction.of("m", "1", {"will_succeed": True}, 0.82)
        assert prediction.available
        assert prediction.confidence == pytest.approx(0.82)

    def test_confidence_is_clamped(self):
        assert Prediction.of("m", "1", {"x": 1}, 4.0).confidence == 1.0
        assert Prediction.of("m", "1", {"x": 1}, -2.0).confidence == 0.0

    def test_errors_are_distinct_from_absence(self):
        """A crashed model and an absent model need different handling."""
        assert Prediction.failed("m", "boom").status is ModelStatus.ERROR
        assert Prediction.unavailable("m").status is ModelStatus.MODEL_NOT_AVAILABLE

    def test_serialises_without_losing_the_null_confidence(self):
        payload = Prediction.unavailable("m").to_dict()
        assert json.dumps(payload)
        assert payload["confidence"] is None


class TestModelRegistry:
    async def test_declared_models_report_unavailable_not_a_guess(self):
        for name in registry.names():
            model = registry.get(name)
            assert model is not None
            if isinstance(model, MLModel):
                prediction = await model.predict({})
                assert prediction.status is ModelStatus.MODEL_NOT_AVAILABLE
                assert prediction.prediction == {}

    def test_nothing_claims_to_be_trained_yet(self):
        assert registry.available() == []

    def test_the_future_models_are_declared_with_schemas(self):
        for name in ("task_success", "strategy_ranking", "risk_classification"):
            model = registry.get(name)
            assert model is not None
            assert model.features, f"{name} declares no feature schema"

    def test_duplicate_registration_is_refused(self):
        local = ModelRegistry()
        local.register(UntrainedModel("m", "", ()))
        with pytest.raises(RuntimeError):
            local.register(UntrainedModel("m", "", ()))

    def test_feature_validation_names_what_is_missing(self):
        model = UntrainedModel(
            "m", "", (FeatureSpec("application", "category"), FeatureSpec("tool", "category"))
        )
        ok, reason = model.validate_features({"application": "chrome"})
        assert not ok
        assert "tool" in reason

    def test_complete_features_validate(self):
        model = UntrainedModel("m", "", (FeatureSpec("a", "number"),))
        assert model.validate_features({"a": 1})[0]

    def test_optional_features_are_not_required(self):
        model = UntrainedModel("m", "", (FeatureSpec("a", "number", required=False),))
        assert model.validate_features({})[0]


class TestConfidence:
    def test_unknown_is_not_actionable(self):
        """The whole point: an unmeasured stage gets no benefit of the doubt."""
        assert not UNKNOWN.actionable
        assert not UNKNOWN.known
        assert UNKNOWN.band is Band.UNKNOWN

    def test_a_high_measurement_is_actionable(self):
        assert Confidence.measured(0.9, source="uia").actionable

    def test_the_threshold_is_a_real_boundary(self):
        assert Confidence.measured(ACT_THRESHOLD, source="x").actionable
        assert not Confidence.measured(ACT_THRESHOLD - 0.01, source="x").actionable

    def test_values_are_clamped(self):
        assert Confidence.measured(5.0, source="x").value == 1.0

    def test_unknown_renders_as_unknown_not_zero(self):
        assert str(UNKNOWN) == "unknown"

    def test_combining_with_an_unknown_yields_unknown(self):
        result = combine([Confidence.measured(0.95, source="a"), UNKNOWN])
        assert not result.known

    def test_combining_takes_the_weakest(self):
        result = combine(
            [Confidence.measured(0.9, source="a"), Confidence.measured(0.6, source="b")]
        )
        assert result.value == pytest.approx(0.6)

    def test_combining_nothing_is_unknown(self):
        assert not combine([]).known


class TestConfidenceReport:
    def test_a_report_with_an_unmeasured_stage_asks(self):
        report = ConfidenceReport()
        report.measure(Stage.INTENT, 0.95, source="classifier")
        report.measure(Stage.TARGET, None, source="no detector ran")
        ask, reason = report.should_ask()
        assert ask
        assert "target" in reason

    def test_a_fully_confident_report_does_not_ask(self):
        report = ConfidenceReport()
        for stage in (Stage.INTENT, Stage.TARGET, Stage.PLANNING):
            report.measure(stage, 0.9, source="x")
        assert report.should_ask()[0] is False

    def test_one_weak_stage_blocks_the_whole_task(self):
        """A confident classifier must not paper over a guessed target."""
        report = ConfidenceReport()
        report.measure(Stage.INTENT, 0.99, source="x")
        report.measure(Stage.TARGET, 0.50, source="ocr")
        ask, reason = report.should_ask()
        assert ask
        assert "target" in reason
        assert report.overall.value == pytest.approx(0.50)

    def test_an_empty_report_asks(self):
        assert ConfidenceReport().should_ask()[0]

    def test_missing_stages_read_as_unknown(self):
        assert not ConfidenceReport().get(Stage.VERIFICATION).known

    def test_serialises_for_the_ui(self):
        report = ConfidenceReport()
        report.measure(Stage.INTENT, 0.9, source="x")
        payload = report.to_dict()
        assert payload["stages"]["intent"]["value"] == pytest.approx(0.9)
        assert "overall" in payload


class TestStrategyIdentifiers:
    def test_the_spec_examples(self):
        assert strategy_id("chrome", "dom", "search") == "chrome_dom_search"
        assert strategy_id("notepad", "keyboard", "open") == "notepad_keyboard_open"

    def test_identifiers_are_stable_across_spellings(self):
        assert strategy_id("Google Chrome", "DOM", "Search") == strategy_id(
            "google chrome", "dom", "search"
        )

    def test_empty_parts_do_not_produce_a_broken_id(self):
        assert strategy_id("", "", "") == "unknown_unknown_unknown"

    def test_the_exe_suffix_does_not_split_one_strategy_into_two(self):
        """Regression: live telemetry produced `msedge_exe_dom_*`."""
        assert strategy_id("msedge.exe", "dom", "search") == strategy_id(
            "msedge", "dom", "search"
        )
        assert "_exe_" not in strategy_id("chrome.exe", "dom", "search")


class TestApplicationProfiles:
    def test_an_unknown_application_still_gets_a_strategy(self):
        """Silently having no strategy is how coordinate-clicking creeps back."""
        registry_ = ProfileRegistry()
        profile = registry_.get("some-app-nobody-has-heard-of")
        assert profile is DEFAULT_PROFILE
        assert profile.observation_sources

    def test_chrome_prefers_the_dom(self):
        assert ProfileRegistry().get("chrome").preferred_observation is ObservationSource.DOM

    def test_the_exe_suffix_and_casing_do_not_matter(self):
        registry_ = ProfileRegistry()
        assert registry_.get("Chrome.exe").name == registry_.get("chrome").name

    def test_notepad_prefers_the_keyboard(self):
        assert ProfileRegistry().get("notepad").preferred_method is ActionMethod.KEYBOARD

    def test_electron_apps_lean_on_pixels_more(self):
        # VS Code exposes a shallow accessibility tree, which the profile records.
        profile = ProfileRegistry().get("code")
        assert ObservationSource.OCR in profile.observation_sources

    def test_seeded_profiles_are_marked_as_such(self):
        """Phase 17 must be able to tell seeded ordering from learned ordering."""
        assert all(p.seeded for p in ProfileRegistry().all())

    def test_a_profile_produces_a_strategy_id(self):
        assert ProfileRegistry().get("chrome").strategy_for("search") == "chrome_dom_search"

    def test_profiles_round_trip(self):
        original = ProfileRegistry().get("chrome")
        restored = ApplicationProfile.from_dict(original.to_dict())
        assert restored.name == original.name
        assert restored.observation_sources == original.observation_sources

    def test_profiles_persist(self, isolated_data):
        registry_ = ProfileRegistry()
        registry_.upsert(
            ApplicationProfile(name="custom", display="Custom", seeded=False)
        )
        registry_.save()

        reloaded = ProfileRegistry()
        assert reloaded.get("custom").display == "Custom"
        assert not reloaded.get("custom").seeded


class TestLearningTelemetry:
    def outcome(self, **kwargs) -> TaskOutcome:
        base = {
            "task_id": "t1",
            "goal": "open chrome",
            "application": "chrome",
            "strategy": "chrome_dom_open",
            "tools": ["open_application"],
            "success": True,
        }
        base.update(kwargs)
        return TaskOutcome(**base)

    def test_a_row_is_written_and_verifies(self, isolated_data):
        log = LearningLog()
        assert log.record(self.outcome())
        rows = log.rows()
        assert len(rows) == 1
        assert rows[0]["strategy"] == "chrome_dom_open"

    def test_secrets_are_refused_not_redacted(self, isolated_data):
        """Omission cannot be wrong the way a redaction filter can."""
        assert contains_forbidden({"password": "hunter2"}) == ["password"]
        assert contains_forbidden({"nested": {"api_key": "x"}}) == ["api_key"]

    def test_parameters_are_a_forbidden_field(self):
        # Tool parameters are where a typed password would live.
        assert "parameters" in contains_forbidden({"parameters": {"text": "my password"}})

    def test_a_row_carrying_a_secret_is_rejected(self, isolated_data, monkeypatch):
        log = LearningLog()
        outcome = self.outcome()
        monkeypatch.setattr(
            outcome, "to_dict", lambda: {"task_id": "t", "api_key": "nvapi-leak"}
        )
        assert log.record(outcome) is False
        assert log.rows() == []

    def test_unmeasured_confidence_stays_null(self, isolated_data):
        log = LearningLog()
        log.record(self.outcome(confidence=None))
        assert log.rows()[0]["confidence"] is None

    def test_a_tampered_row_is_dropped(self, isolated_data):
        log = LearningLog()
        log.record(self.outcome())
        path = log.path
        entry = json.loads(path.read_text(encoding="utf-8").strip())
        entry["success"] = False
        path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
        assert log.rows() == []

    def test_stats_say_honestly_that_it_cannot_train_yet(self, isolated_data):
        log = LearningLog()
        for i in range(5):
            log.record(self.outcome(task_id=f"t{i}"))
        stats = log.stats()
        assert stats["rows"] == 5
        assert stats["trainable"] is False
        assert "200 rows" in stats["reason"]

    def test_empty_stats_do_not_claim_a_success_rate(self, isolated_data):
        stats = LearningLog().stats()
        assert stats["rows"] == 0
        assert "success_rate" not in stats

    def test_timings_serialise(self):
        assert StageTiming(total_ms=120).to_dict()["total_ms"] == 120


class TestOutcomeFromRecord:
    def test_it_never_copies_tool_parameters(self, isolated_data):
        """The load-bearing privacy property, tested on a realistic record."""
        from agent.state import StepRecord, TaskRecord, TaskStatus
        from intelligence.telemetry import outcome_from_record

        record = TaskRecord(task_id="t1", request="type my password", status=TaskStatus.COMPLETED)
        record.steps = [
            StepRecord(
                index=0,
                tool="type_text",
                parameters={"text": "hunter2-secret"},
                success=True,
            )
        ]

        payload = outcome_from_record(record, application="notepad").to_dict()
        assert "hunter2-secret" not in json.dumps(payload)
        assert payload["tools"] == ["type_text"]

    def test_it_derives_a_strategy_identifier(self, isolated_data):
        from agent.state import StepRecord, TaskRecord, TaskStatus
        from intelligence.telemetry import outcome_from_record

        record = TaskRecord(task_id="t1", request="open chrome", status=TaskStatus.COMPLETED)
        record.steps = [
            StepRecord(index=0, tool="open_application", parameters={}, success=True)
        ]

        outcome = outcome_from_record(record, application="chrome")
        assert outcome.strategy == "chrome_dom_open_application"
        assert outcome.success

    def test_verification_is_unknown_when_nothing_verified(self, isolated_data):
        from agent.state import TaskRecord, TaskStatus
        from intelligence.telemetry import outcome_from_record

        record = TaskRecord(task_id="t1", request="x", status=TaskStatus.COMPLETED)
        assert outcome_from_record(record).verification == "unknown"
