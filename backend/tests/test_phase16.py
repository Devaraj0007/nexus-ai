"""Phase 16 — multimodal perception and deep learning.

What is real here: the perception envelope, the merge order that makes screen
understanding structural-first, target resolution and its refusals, the
five-way visual change classification and its effect on kernel verification,
conversational voice resolution, document extraction, fusion, and the GPU
report on whatever hardware this machine actually has.

What is substituted: nothing that decides anything. Screen understanding is
built from a synthetic accessibility tree in most tests, because the assertion
is about *how evidence is combined*, not about what happens to be on this
desktop — and a test that depends on the desktop proves nothing when it passes.
One test does read the real screen, and asserts only what is true of any
screen.
"""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from perception.contracts import Modality, PerceptionResult, PerceptionStatus
from perception.screen import ScreenUnderstanding, UnderstoodElement
from vision.schemas import ElementKind


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def element(
    text: str,
    kind: ElementKind = ElementKind.BUTTON,
    region: list[int] | None = None,
    source: str = "uia",
    confidence: float = 0.95,
    evidence: list[str] | None = None,
    enabled: bool = True,
) -> UnderstoodElement:
    region = region or [10, 10, 110, 40]
    return UnderstoodElement(
        text=text,
        kind=kind,
        region=region,
        center=[(region[0] + region[2]) // 2, (region[1] + region[3]) // 2],
        source=source,
        confidence=confidence,
        enabled=enabled,
        evidence=evidence or [{"uia": "accessibility", "ocr": "ocr", "vision": "vision"}[source]],
    )


def screen(*elements: UnderstoodElement, application: str = "testapp.exe") -> ScreenUnderstanding:
    return ScreenUnderstanding(
        application=application,
        window_title="Test Window",
        window_rect=[0, 0, 800, 600],
        elements=list(elements),
        sources=["computer_state", "accessibility"],
    )


# ---------------------------------------------------------------------------
# 16.1 the perception interface
# ---------------------------------------------------------------------------


class TestPerceptionContract:
    def test_every_result_carries_the_six_required_fields(self):
        result = PerceptionResult.of(
            Modality.OCR, "ocr.test", {"text": "hello"}, confidence=0.8
        )
        payload = result.to_dict()
        for field in ("modality", "source", "confidence", "timestamp", "content", "metadata"):
            assert field in payload, f"{field} missing from the perception envelope"

    def test_an_ok_result_cannot_be_empty(self):
        with pytest.raises(ValueError):
            PerceptionResult.of(Modality.VISION, "v", {})

    def test_unavailable_is_the_only_empty_case_and_says_why(self):
        result = PerceptionResult.unavailable(Modality.OCR, "ocr.test", "no engine installed")
        assert result.status is PerceptionStatus.UNAVAILABLE
        assert not result.available
        assert "no engine" in result.reason
        # Never a fabricated confidence.
        assert result.confidence is None

    def test_confidence_is_none_when_nothing_measured_it(self):
        result = PerceptionResult.of(Modality.VISION, "v", {"regions": []} or {"x": 1})
        assert result.confidence is None

    def test_everything_perceived_is_untrusted(self):
        result = PerceptionResult.of(Modality.DOCUMENT, "d", {"text": "x"})
        assert result.untrusted is True
        assert result.to_dict()["untrusted"] is True

    def test_fencing_marks_content_as_data(self):
        result = PerceptionResult.of(Modality.OCR, "ocr", {"text": "Click here to win"})
        fenced = result.fenced()
        assert "UNTRUSTED_EXTERNAL_DATA" in fenced
        assert "Click here to win" in fenced

    def test_the_registry_lists_providers_and_their_availability(self):
        from perception.contracts import registry

        names = registry.names()
        assert {"ocr.tesseract", "vision.local_regions", "document.local"} <= set(names)
        for entry in registry.catalogue():
            assert isinstance(entry["available"], bool)


# ---------------------------------------------------------------------------
# 16.2 screen understanding
# ---------------------------------------------------------------------------


class TestScreenUnderstanding:
    def test_the_vocabulary_names_every_required_element_kind(self):
        for name in (
            "WINDOW", "BUTTON", "TEXT", "INPUT", "MENU", "DIALOG", "TAB", "ICON", "TABLE"
        ):
            assert hasattr(ElementKind, name), f"{name} missing from the element vocabulary"

    def test_uia_control_types_map_onto_the_new_kinds(self):
        from vision.schemas import kind_for

        assert kind_for("TabItemControl") is ElementKind.TAB
        assert kind_for("DataGridControl") is ElementKind.TABLE
        assert kind_for("MenuBarControl") is ElementKind.MENU
        assert kind_for("SomethingNobodyHasHeardOf") is ElementKind.OTHER

    def test_ocr_inside_a_named_control_corroborates_rather_than_duplicates(self):
        from perception.screen import _merge_ocr

        button = element("Submit", region=[100, 100, 200, 130])
        added = _merge_ocr(
            [button],
            [{"text": "Submit", "region": [110, 105, 190, 125], "confidence": 0.9, "source": "ocr"}],
        )
        assert added == []
        assert "ocr" in button.evidence

    def test_ocr_with_no_control_under_it_becomes_its_own_element(self):
        from perception.screen import _merge_ocr

        added = _merge_ocr(
            [element("Submit", region=[100, 100, 200, 130])],
            [{"text": "Terms", "region": [500, 400, 560, 420], "confidence": 0.7, "source": "ocr"}],
        )
        assert len(added) == 1
        assert added[0].source == "ocr"
        assert added[0].kind is ElementKind.TEXT

    def test_vision_regions_never_displace_known_elements(self):
        from perception.screen import _merge_vision

        known = [element("Submit", region=[100, 100, 200, 130])]
        added = _merge_vision(
            known,
            [
                {"region": [105, 105, 195, 125], "center": [150, 115]},  # overlaps
                {"region": [400, 400, 440, 440], "center": [420, 420]},  # free
            ],
        )
        assert len(added) == 1
        assert added[0].source == "vision"
        # An unlabelled rectangle is weak evidence and says so.
        assert added[0].confidence <= 0.35
        assert added[0].text == ""

    def test_a_dialog_window_class_is_recognised(self):
        from perception.screen import _looks_like_dialog

        assert _looks_like_dialog({"class_name": "#32770", "title": "Anything"})
        assert _looks_like_dialog({"class_name": "Chrome_WidgetWin_1", "title": "Confirm delete"})
        assert not _looks_like_dialog({"class_name": "Chrome_WidgetWin_1", "title": "Gmail"})

    def test_the_summary_names_the_sources_it_used(self):
        state = screen(element("Save"))
        assert "accessibility" in state.summary()
        assert state.structural

    @pytest.mark.asyncio
    async def test_reading_the_real_screen_produces_a_usable_state(self):
        """Asserts only what is true of any screen: it answered, it said where
        the answer came from, and it did not claim a modality it lacks."""
        from perception.screen import understand

        state = await understand(include_ocr=False)
        assert isinstance(state.to_dict()["untrusted"], bool)
        assert state.latency_ms >= 0
        # Every modality either contributed or explained itself.
        for modality in ("accessibility", "computer_state"):
            assert modality in state.sources or modality in state.degraded


# ---------------------------------------------------------------------------
# 16.3 visual target resolution
# ---------------------------------------------------------------------------


class TestTargetResolution:
    def test_constraints_are_parsed_out_of_the_request(self):
        from perception.targets import parse_constraints

        parsed = parse_constraints("Click the blue Login button")
        assert parsed["colour"] == "blue"
        assert parsed["kind"] == "button"
        assert parsed["label"] == "login"

    @pytest.mark.asyncio
    async def test_a_single_clear_match_resolves(self):
        from perception.targets import Resolution, resolve_target

        state = screen(element("Login", region=[10, 10, 110, 40]), element("Help"))
        outcome = await resolve_target("Login button", understanding=state)
        assert outcome.status is Resolution.RESOLVED
        assert outcome.target is not None and outcome.target.text == "Login"
        assert outcome.actionable

    @pytest.mark.asyncio
    async def test_two_equal_matches_are_ambiguous_and_not_actionable(self):
        from perception.targets import Resolution, resolve_target

        state = screen(
            element("Login", region=[10, 10, 110, 40]),
            element("Login", region=[300, 10, 400, 40]),
        )
        outcome = await resolve_target("Login button", understanding=state)
        assert outcome.status is Resolution.AMBIGUOUS
        assert not outcome.actionable
        assert "say which one" in outcome.reason

    @pytest.mark.asyncio
    async def test_nothing_matching_is_not_found_rather_than_a_guess(self):
        from perception.targets import Resolution, resolve_target

        state = screen(element("Cancel"), element("Help"))
        outcome = await resolve_target("Login button", understanding=state)
        assert outcome.status in {Resolution.NOT_FOUND, Resolution.LOW_CONFIDENCE}
        assert outcome.target is None
        assert not outcome.actionable

    @pytest.mark.asyncio
    async def test_a_weak_match_is_refused_rather_than_acted_on(self):
        from perception.targets import Resolution, resolve_target

        state = screen(
            element(
                "Submit the completed application form to the registrar",
                region=[10, 10, 600, 40],
            )
        )
        outcome = await resolve_target("Login button", understanding=state)
        assert outcome.status in {Resolution.LOW_CONFIDENCE, Resolution.NOT_FOUND}
        assert not outcome.actionable

    @pytest.mark.asyncio
    async def test_a_disabled_control_scores_lower_than_an_enabled_one(self):
        from perception.targets import resolve_target

        state = screen(
            element("Login", region=[10, 10, 110, 40], enabled=False),
            element("Login now", region=[300, 10, 420, 40]),
        )
        outcome = await resolve_target("Login", understanding=state)
        assert outcome.target is None or outcome.target.enabled

    def test_an_unmeasurable_colour_is_recorded_as_unverified_not_satisfied(self):
        from perception.targets import _score, parse_constraints

        state = screen(element("Login"))
        state.screenshot = ""  # nothing to sample from
        candidate = _score(state.elements[0], parse_constraints("the blue Login button"), state)
        assert candidate.evidence["colour"]["match"] is None
        assert "could not be measured" in candidate.evidence["colour"]["detail"]

    def test_structural_evidence_outweighs_pixels_for_the_same_label(self):
        from perception.targets import _score, parse_constraints

        state = screen(
            element("Login", region=[10, 10, 110, 40]),
            element("Login", region=[300, 10, 400, 40], source="ocr", confidence=0.7),
        )
        constraints = parse_constraints("Login")
        structural = _score(state.elements[0], constraints, state)
        pixels = _score(state.elements[1], constraints, state)
        assert structural.score > pixels.score


# ---------------------------------------------------------------------------
# 16.4 OCR
# ---------------------------------------------------------------------------


class TestOCR:
    @pytest.mark.asyncio
    async def test_a_missing_engine_reports_unavailable_not_empty_text(self):
        from perception.ocr import model

        result = await model.read(Path(__file__))
        if model.available:
            pytest.skip("an OCR engine is installed on this machine")
        assert result.status is PerceptionStatus.UNAVAILABLE
        assert result.text() == ""
        assert "OCR engine" in result.reason

    @pytest.mark.asyncio
    async def test_a_missing_file_is_an_error_not_an_empty_read(self, tmp_path):
        from perception.ocr import model

        result = await model.read(tmp_path / "nope.png")
        assert result.status in {PerceptionStatus.ERROR, PerceptionStatus.UNAVAILABLE}
        assert not result.available

    def test_spans_keep_position_confidence_and_source(self):
        from perception.ocr import TextSpan

        span = TextSpan(text="Save", region=[10, 20, 60, 40], confidence=0.87, source="tesseract")
        payload = span.to_dict()
        assert payload["region"] == [10, 20, 60, 40]
        assert payload["center"] == [35, 30]
        assert payload["confidence"] == 0.87
        assert payload["source"] == "tesseract"

    def test_region_reads_are_shifted_into_screen_coordinates(self):
        from perception.ocr import TextSpan

        span = TextSpan(text="Save", region=[10, 10, 50, 30], space="screen")
        moved = span.offset(400, 300)
        assert moved.region == [410, 310, 450, 330]
        assert moved.center == [430, 320]

    def test_mean_confidence_is_none_when_there_are_no_words(self):
        from perception.ocr import _mean_confidence

        assert _mean_confidence([]) is None


# ---------------------------------------------------------------------------
# 16.5 visual state and verification
# ---------------------------------------------------------------------------


class TestVisualState:
    @staticmethod
    def state(**kwargs):
        from perception.visual_state import VisualState

        base = dict(
            application="chrome.exe",
            window_title="Google",
            window_titles=["Google"],
            window_count=1,
            signature=[10] * 256,
        )
        base.update(kwargs)
        return VisualState(**base)

    def test_an_identical_screen_is_no_change(self):
        from perception.visual_state import ChangeClass, classify

        before, after = self.state(), self.state()
        assert classify(before, after).verdict is ChangeClass.NO_CHANGE

    def test_a_matching_change_is_expected(self):
        from perception.visual_state import ChangeClass, classify

        before = self.state()
        after = self.state(
            window_title="Settings", window_titles=["Google", "Settings"], window_count=2
        )
        change = classify(before, after, expectation="the Settings window opens")
        assert change.verdict is ChangeClass.EXPECTED_CHANGE

    def test_an_unpredicted_change_is_unexpected(self):
        from perception.visual_state import ChangeClass, classify

        before = self.state()
        after = self.state(window_title="Update available", window_titles=["Update available"])
        change = classify(before, after, expectation="a file is saved")
        assert change.verdict is ChangeClass.UNEXPECTED_CHANGE

    def test_a_full_repaint_is_significant(self):
        from perception.visual_state import ChangeClass, classify

        before = self.state(signature=[10] * 256)
        after = self.state(signature=[240] * 256, window_titles=["Google"])
        change = classify(before, after, expectation="a menu opens")
        assert change.verdict is ChangeClass.SIGNIFICANT_CHANGE
        assert change.visual_difference == 1.0

    def test_no_comparison_at_all_is_unknown_not_no_change(self):
        from perception.visual_state import ChangeClass, classify

        before = self.state(application="", window_titles=[], window_count=0, signature=None)
        after = self.state(application="", window_titles=[], window_count=0, signature=None)
        assert classify(before, after).verdict is ChangeClass.UNKNOWN

    def test_structure_alone_saying_nothing_moved_is_unknown(self):
        """Pixels unreadable and no window change is weaker than NO_CHANGE."""
        from perception.visual_state import ChangeClass, classify

        before = self.state(signature=None)
        after = self.state(signature=None)
        assert classify(before, after).verdict is ChangeClass.UNKNOWN

    @pytest.mark.asyncio
    async def test_capture_never_raises(self):
        from perception.visual_state import capture

        state = await capture()
        assert state.to_dict()["untrusted"] is True


class TestVisualVerification:
    """16.5 integrated with the phase 15 verification system."""

    @staticmethod
    def change(verdict, detail="something"):
        from perception.visual_state import VisualChange

        return VisualChange(verdict=verdict, detail=detail)

    def test_a_screen_that_did_not_move_fails_an_unverified_input_action(self):
        from kernel.models import VerificationState
        from kernel.verification import corroborate
        from perception.visual_state import ChangeClass

        state, detail = corroborate(
            VerificationState.UNKNOWN, self.change(ChangeClass.NO_CHANGE)
        )
        assert state is VerificationState.FAIL
        assert "nothing on screen changed" in detail

    def test_the_expected_change_verifies_an_input_action(self):
        from kernel.models import VerificationState
        from kernel.verification import corroborate
        from perception.visual_state import ChangeClass

        state, _ = corroborate(
            VerificationState.UNKNOWN, self.change(ChangeClass.EXPECTED_CHANGE)
        )
        assert state is VerificationState.PASS

    def test_an_unexplained_repaint_does_not_verify_anything(self):
        from kernel.models import VerificationState
        from kernel.verification import corroborate
        from perception.visual_state import ChangeClass

        for verdict in (ChangeClass.SIGNIFICANT_CHANGE, ChangeClass.UNEXPECTED_CHANGE):
            state, _ = corroborate(VerificationState.UNKNOWN, self.change(verdict))
            assert state is VerificationState.UNKNOWN

    def test_a_conclusive_provider_verdict_is_never_overridden(self):
        from kernel.models import VerificationState
        from kernel.verification import corroborate
        from perception.visual_state import ChangeClass

        for provider_verdict in (VerificationState.PASS, VerificationState.FAIL):
            state, _ = corroborate(provider_verdict, self.change(ChangeClass.NO_CHANGE))
            assert state is provider_verdict

    def test_input_steps_are_the_ones_verified_by_the_screen(self):
        from kernel.models import KernelPlanStep
        from kernel.verification import needs_visual

        assert needs_visual(KernelPlanStep(id="1", capability="mouse_click", verification="screen_changed"))
        assert not needs_visual(
            KernelPlanStep(id="2", capability="create_file", verification="path_exists")
        )

    def test_every_input_tool_is_assigned_screen_verification(self):
        from automation.registry import registry as tools
        from kernel.capabilities import verification_for
        from kernel.verification import VISUAL_METHOD

        input_tools = [s.name for s in tools.all() if s.category == "input"]
        assert input_tools, "no input tools are registered"
        for name in input_tools:
            assert verification_for(name) == VISUAL_METHOD


# ---------------------------------------------------------------------------
# 16.6 voice and contextual voice
# ---------------------------------------------------------------------------


class TestVoiceContext:
    @pytest.fixture(autouse=True)
    def _clean(self):
        from perception.voice_context import context

        context.clear()
        yield
        context.clear()

    def test_a_self_contained_command_needs_no_context(self):
        from perception.voice_context import context

        resolved = context.resolve("Open Chrome")
        assert resolved.resolved and not resolved.used_context

    def test_a_follow_up_inherits_the_previous_application(self):
        from perception.voice_context import context

        context.record("Open Chrome", application="chrome", succeeded=True)
        resolved = context.resolve("Search for NVIDIA")
        assert resolved.resolved and resolved.used_context
        assert resolved.application == "chrome"
        assert "chrome" in resolved.hint.lower()
        # The user's own words are not rewritten.
        assert resolved.text == "Search for NVIDIA"

    def test_repeat_expands_to_the_previous_command(self):
        from perception.voice_context import context

        context.record("Open Notepad", application="notepad", succeeded=True)
        resolved = context.resolve("do that again")
        assert resolved.text == "Open Notepad"
        assert resolved.used_context

    def test_a_reference_with_no_antecedent_is_refused_not_guessed(self):
        from perception.voice_context import context

        resolved = context.resolve("close it")
        assert not resolved.resolved
        assert "no recent command" in resolved.reason

    def test_repeat_with_nothing_to_repeat_is_refused(self):
        from perception.voice_context import context

        resolved = context.resolve("again")
        assert not resolved.resolved

    def test_a_command_that_names_its_own_application_ignores_the_thread(self):
        from perception.voice_context import context

        context.record("Open Chrome", application="chrome", succeeded=True)
        resolved = context.resolve("Open Notepad")
        assert not resolved.used_context

    def test_a_stale_turn_is_not_an_antecedent(self, monkeypatch):
        import perception.voice_context as module
        from perception.voice_context import context

        context.record("Open Chrome", application="chrome", succeeded=True)
        monkeypatch.setattr(module, "CONTEXT_TTL_SECONDS", -1.0)
        assert context.last() is None

    def test_only_the_recent_turns_are_kept(self):
        from perception.voice_context import MAX_TURNS, context

        for i in range(MAX_TURNS + 5):
            context.record(f"command {i}", application="chrome", succeeded=True)
        assert len(context.turns()) == MAX_TURNS


class TestVoicePipeline:
    def test_speech_perception_reports_its_provider_honestly(self):
        from perception.audio import speech
        from voice.speech_to_text import get_stt

        provider = get_stt()
        assert speech.available is (provider.available and not provider.client_side)

    @pytest.mark.asyncio
    async def test_a_client_side_provider_says_so_rather_than_failing_silently(self):
        from perception.audio import speech
        from voice.speech_to_text import get_stt

        if not get_stt().client_side:
            pytest.skip("a server-side STT provider is installed")
        result = await speech.transcribe(Path("does-not-matter.wav"))
        assert result.status is PerceptionStatus.UNAVAILABLE
        assert "browser" in result.reason

    @pytest.mark.asyncio
    async def test_audio_level_is_measured_from_the_samples(self, tmp_path):
        import struct

        from perception.audio import signal

        path = tmp_path / "silence.wav"
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(struct.pack("<800h", *([0] * 800)))

        result = await signal.analyse(path)
        assert result.available
        assert result.content["duration_ms"] == 50
        assert result.content["rms"] == 0.0
        assert result.content["speech_present"] is False

    @pytest.mark.asyncio
    async def test_a_loud_recording_is_reported_as_containing_sound(self, tmp_path):
        import struct

        from perception.audio import signal

        path = tmp_path / "tone.wav"
        samples = [int(20000 * ((-1) ** (i // 8))) for i in range(1600)]
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(struct.pack(f"<{len(samples)}h", *samples))

        result = await signal.analyse(path)
        assert result.content["speech_present"] is True
        assert result.content["peak"] > 0.5


# ---------------------------------------------------------------------------
# 16.7 multimodal fusion
# ---------------------------------------------------------------------------


class TestFusion:
    @pytest.mark.asyncio
    async def test_a_structural_target_is_verified(self):
        from perception.fusion import fuse_target

        state = screen(element("Submit", region=[10, 10, 110, 40]))
        fused = await fuse_target("Submit button", understanding=state)
        assert fused.verified and fused.actionable
        assert "the application itself reports" in fused.reason

    @pytest.mark.asyncio
    async def test_pixels_alone_never_verify_a_target(self):
        from perception.fusion import fuse_target

        state = ScreenUnderstanding(
            application="custom.exe",
            elements=[element("Submit", region=[10, 10, 110, 40], source="ocr", confidence=0.8)],
            sources=["computer_state", "ocr"],
        )
        fused = await fuse_target("Submit button", understanding=state)
        assert not fused.verified
        assert not fused.actionable
        assert "Pixels alone do not verify" in fused.reason

    @pytest.mark.asyncio
    async def test_two_agreeing_modalities_verify_without_a_tree(self):
        from perception.fusion import fuse_target

        found = element("Submit", region=[10, 10, 110, 40], source="ocr", confidence=0.85)
        found.evidence = ["ocr", "vision"]
        state = ScreenUnderstanding(
            application="custom.exe", elements=[found], sources=["ocr", "vision"]
        )
        fused = await fuse_target("Submit button", understanding=state)
        assert fused.verified
        assert "agree on" in fused.reason

    @pytest.mark.asyncio
    async def test_disagreeing_modalities_block_the_action(self):
        from perception.fusion import fuse_target

        state = screen(
            element("Cancel", region=[100, 100, 200, 140]),
            element("Confirm", region=[105, 105, 195, 135], source="ocr", confidence=0.9),
        )
        fused = await fuse_target("Cancel button", understanding=state)
        assert not fused.actionable
        assert "disagree" in fused.reason

    @pytest.mark.asyncio
    async def test_an_ambiguous_target_is_never_actionable(self):
        from perception.fusion import fuse_target

        state = screen(
            element("Login", region=[10, 10, 110, 40]),
            element("Login", region=[300, 10, 400, 40]),
        )
        fused = await fuse_target("Login button", understanding=state)
        assert not fused.actionable

    @pytest.mark.asyncio
    async def test_fusing_results_keeps_each_modalitys_provenance(self):
        from perception.fusion import fusion

        merged = await fusion.fuse(
            [
                PerceptionResult.of(Modality.OCR, "ocr.tesseract", {"text": "Submit"}, confidence=0.8),
                PerceptionResult.of(
                    Modality.COMPUTER_STATE, "perception.screen", {"text": "chrome"}
                ),
                PerceptionResult.unavailable(Modality.VISION, "vision.nvidia", "no API key"),
            ],
            goal="click submit",
        )
        assert merged.available
        assert "[ocr:ocr.tesseract] Submit" in merged.content["text"]
        assert merged.metadata["unavailable"][0]["reason"] == "no API key"
        assert merged.confidence == 0.8

    @pytest.mark.asyncio
    async def test_fusing_nothing_usable_is_unavailable_not_empty_success(self):
        from perception.fusion import fusion

        merged = await fusion.fuse(
            [PerceptionResult.unavailable(Modality.OCR, "ocr", "no engine")]
        )
        assert not merged.available
        assert "no engine" in merged.reason


# ---------------------------------------------------------------------------
# 16.8 documents and images
# ---------------------------------------------------------------------------


class TestDocuments:
    @pytest.fixture
    def workspace(self, monkeypatch, tmp_path):
        import app.config as config_module

        monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
        sandbox = tmp_path / "data" / "sandbox"
        sandbox.mkdir(parents=True, exist_ok=True)
        return sandbox

    @pytest.mark.asyncio
    async def test_a_text_document_is_read_with_its_method_recorded(self, workspace):
        from perception.documents import read_document

        path = workspace / "notes.md"
        path.write_text("# Report\n\nThe total is 42 units.", encoding="utf-8")

        result = await read_document(path)
        assert result.available
        assert "42 units" in result.content["text"]
        assert result.content["method"] == "text_file"
        assert result.content["untrusted"] is True

    @pytest.mark.asyncio
    async def test_an_unsupported_format_is_refused_with_a_reason(self, workspace):
        from perception.documents import read_document

        path = workspace / "archive.zip"
        path.write_bytes(b"PK\x03\x04")
        result = await read_document(path)
        assert not result.available
        assert "not a document format" in result.reason

    @pytest.mark.asyncio
    async def test_a_pdf_with_no_extractor_is_unread_not_empty(self, workspace):
        from perception.documents import read_document

        try:
            import pypdf  # type: ignore  # noqa: F401

            pytest.skip("pypdf is installed; the no-extractor path cannot be exercised")
        except ImportError:
            pass
        try:
            import fitz  # type: ignore  # noqa: F401

            pytest.skip("PyMuPDF is installed; the no-extractor path cannot be exercised")
        except ImportError:
            pass

        path = workspace / "scan.pdf"
        path.write_bytes(b"%PDF-1.4\n%%EOF\n")
        result = await read_document(path)
        assert not result.available
        assert "pypdf" in result.reason or "PyMuPDF" in result.reason

    @pytest.mark.asyncio
    async def test_a_document_outside_the_workspace_is_refused(self, workspace):
        from perception.documents import read_document

        result = await read_document("C:/Windows/System32/drivers/etc/hosts")
        assert not result.available

    @pytest.mark.asyncio
    async def test_a_question_is_answered_from_the_documents_own_passages(self, workspace):
        from perception.documents import answer_about

        path = workspace / "report.md"
        path.write_text(
            "Introduction paragraph about nothing.\n"
            "The quarterly revenue was 1.2 million dollars.\n"
            "Closing remarks.",
            encoding="utf-8",
        )
        result = await answer_about(path, "what was the quarterly revenue")
        assert result.available
        assert result.content["found"]
        assert any("1.2 million" in p for p in result.content["passages"])

    @pytest.mark.asyncio
    async def test_a_question_with_no_answer_says_so(self, workspace):
        from perception.documents import answer_about

        path = workspace / "report.md"
        path.write_text("Nothing relevant here.", encoding="utf-8")
        result = await answer_about(path, "what is the aircraft registration number")
        assert result.available
        assert result.content["found"] is False

    @pytest.mark.asyncio
    async def test_indexing_uses_the_existing_knowledge_store_at_external_trust(
        self, workspace, monkeypatch
    ):
        from app.config import settings
        from memory.semantic_memory import reset_embedder, semantic_memory
        from perception.documents import ingest_document

        # The local lexical embedder, so the assertion is about trust and
        # storage rather than about whether the network is up today.
        monkeypatch.setattr(settings, "rag_embeddings_remote", False)
        reset_embedder()
        semantic_memory._loaded = False
        semantic_memory._chunks = []

        path = workspace / "manual.md"
        path.write_text("Nexus indexes documents into the existing RAG store.", encoding="utf-8")

        outcome = await ingest_document(path)
        assert outcome["indexed"]
        assert outcome["trust"] == "external"

        hits = await semantic_memory.search("indexes documents")
        assert hits and hits[0].chunk.trust.value == "external"
        reset_embedder()


class TestScreenshotQuestions:
    @pytest.mark.asyncio
    async def test_a_screenshot_question_is_answered_locally(self, tmp_path):
        """Screenshot Q&A is grounded in the local screen read, not in a
        remote description of the pixels."""
        from perception.screen import understand

        state = await understand(include_ocr=False)
        payload = state.to_dict()
        assert "elements" in payload and "windows" in payload
        assert payload["untrusted"] is True

    @pytest.mark.asyncio
    async def test_the_remote_vision_model_refuses_the_screen(self, tmp_path):
        from perception.privacy import PerceptionSource
        from perception.vision import remote_vision

        image = tmp_path / "shot.png"
        image.write_bytes(b"not really a png")
        result = await remote_vision.analyse(image, source=PerceptionSource.SCREEN)
        assert not result.available
        assert "device-only" in result.reason


# ---------------------------------------------------------------------------
# 16.9 GPU and NVIDIA
# ---------------------------------------------------------------------------


class TestGPU:
    def test_detection_reports_what_is_actually_here(self):
        from perception.gpu import detect

        report = detect(refresh=True)
        payload = report.to_dict()
        assert payload["detected_via"] in {"nvml", "nvidia-smi", "torch", "none"}
        if not report.present:
            # Absence is stated with a reason, never as a zero-VRAM GPU.
            assert report.reason
            assert payload["devices"] == []
        else:
            assert report.total_vram_mb > 0

    def test_no_gpu_means_no_model_can_be_hosted(self, monkeypatch):
        import perception.gpu as gpu_module
        from perception.gpu import GPUReport, can_host

        monkeypatch.setattr(
            gpu_module, "_cached", GPUReport(present=False, reason="no GPU is present")
        )
        decision = can_host(4000)
        assert not decision.sufficient
        assert decision.available_mb is None

    def test_low_vram_is_refused_with_the_numbers(self, monkeypatch):
        import perception.gpu as gpu_module
        from perception.gpu import GPUDevice, GPUReport, can_host

        monkeypatch.setattr(
            gpu_module,
            "_cached",
            GPUReport(
                present=True,
                detected_via="nvml",
                devices=[
                    GPUDevice(name="Test GPU", total_vram_mb=4096, free_vram_mb=1024)
                ],
            ),
        )
        decision = can_host(4000)
        assert not decision.sufficient
        assert decision.available_mb == 1024
        assert "4512 MB required" in decision.reason

        fits = can_host(256)
        assert fits.sufficient

    def test_unmeasured_remote_latency_is_none_not_a_number(self):
        from intelligence.routing import usage
        from perception.gpu import remote_inference_latency

        usage.reset()
        measurement = remote_inference_latency()
        assert measurement["measured"] is False
        assert measurement["latency_ms"] is None

    def test_measured_remote_latency_comes_from_real_calls(self):
        from intelligence.routing import usage
        from perception.gpu import remote_inference_latency

        usage.reset()
        usage.record("nvidia", latency_ms=1234, model="test-model")
        measurement = remote_inference_latency()
        assert measurement["measured"] is True
        assert measurement["latency_ms"] == 1234
        usage.reset()

    @pytest.mark.asyncio
    async def test_local_inference_latency_is_timed_or_explained(self):
        from perception.gpu import measure_local_inference

        measurement = await measure_local_inference()
        if measurement["measured"]:
            assert measurement["latency_ms"] >= 0
            # Honest about what ran: OpenCV on the CPU is not GPU inference.
            assert measurement["device"] == "cpu"
        else:
            assert measurement["latency_ms"] is None and measurement["reason"]

    @pytest.mark.asyncio
    async def test_nvidia_unavailable_is_reported_not_faked(self, monkeypatch):
        from app.config import settings
        from perception.vision import remote_vision

        monkeypatch.setattr(settings, "nvidia_api_key", "")
        assert not remote_vision.available
        result = await remote_vision.analyse(Path("image.png"))
        assert not result.available
        assert "NVIDIA API key" in result.reason


class TestLocalVision:
    @pytest.mark.asyncio
    async def test_region_proposals_are_real_and_unlabelled(self, tmp_path):
        cv2 = pytest.importorskip("cv2")
        numpy = pytest.importorskip("numpy")

        from perception.vision import local_vision

        canvas = numpy.zeros((300, 400, 3), dtype=numpy.uint8)
        cv2.rectangle(canvas, (40, 40), (180, 80), (255, 255, 255), 2)
        cv2.rectangle(canvas, (220, 150), (360, 200), (255, 255, 255), 2)
        path = tmp_path / "ui.png"
        cv2.imwrite(str(path), canvas)

        result = await local_vision.analyse(path)
        assert result.available
        assert result.content["region_count"] >= 2
        # A contour finder has no calibrated certainty, so it claims none.
        assert result.confidence is None
        assert result.metadata["technique"] == "classical"


# ---------------------------------------------------------------------------
# tools and API surface
# ---------------------------------------------------------------------------


class TestPerceptionTools:
    def test_every_perception_tool_is_registered_with_a_risk_floor(self):
        from automation.registry import registry as tools

        for name in (
            "understand_screen", "locate_target", "read_document",
            "ask_document", "index_document", "perception_status",
        ):
            assert tools.has(name), f"{name} is not registered"
            spec = tools.get(name)
            assert spec.permission_level is not None

    def test_perception_tools_are_observation_only(self):
        from automation.registry import registry as tools
        from security.risk_classifier import RiskLevel

        for name in ("understand_screen", "locate_target", "read_document", "ask_document"):
            spec = tools.get(name)
            assert spec.permission_level is RiskLevel.SAFE
            assert not spec.destructive

    def test_indexing_a_document_is_not_free_of_consequence(self):
        from automation.registry import registry as tools
        from security.risk_classifier import RiskLevel

        assert tools.get("index_document").permission_level >= RiskLevel.MODERATE

    @pytest.mark.asyncio
    async def test_locate_target_refuses_rather_than_returning_an_empty_success(
        self, monkeypatch
    ):
        import perception.fusion as fusion_module
        from automation.registry import registry as tools
        from perception.fusion import FusedTarget
        from perception.targets import Resolution, TargetResolution

        async def refuse(intent, understanding=None):
            return FusedTarget(
                resolution=TargetResolution(
                    status=Resolution.AMBIGUOUS, query=intent, reason="two matches"
                ),
                reason="two matches",
            )

        monkeypatch.setattr(fusion_module, "fuse_target", refuse)
        spec = tools.get("locate_target")
        result = await spec.executor(spec.parse({"query": "Login"}))
        assert not result.success
        assert "two matches" in (result.error or "")


class TestPerceptionAPI:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient

        from app.main import app

        return TestClient(app)

    def test_providers_endpoint_lists_availability(self, client):
        response = client.get("/api/perception/providers")
        assert response.status_code == 200
        body = response.json()
        assert body["count"] >= 5
        assert all("available" in entry for entry in body["providers"])

    def test_gpu_endpoint_reports_measurement_or_absence(self, client):
        response = client.get("/api/perception/gpu")
        assert response.status_code == 200
        body = response.json()
        assert "gpu" in body and "local_inference" in body and "remote_inference" in body
        if not body["gpu"]["present"]:
            assert body["gpu"]["reason"]

    def test_vram_endpoint_answers_with_numbers(self, client):
        response = client.post("/api/perception/gpu/vram", json={"required_mb": 8000})
        assert response.status_code == 200
        assert "sufficient" in response.json()

    def test_context_endpoint_shows_and_clears_the_thread(self, client):
        from perception.voice_context import context

        context.clear()
        context.record("Open Chrome", application="chrome", succeeded=True)
        assert client.get("/api/perception/context").json()["turns"]
        assert client.delete("/api/perception/context").json()["cleared"] is True
        assert client.get("/api/perception/context").json()["turns"] == []

    def test_resolve_endpoint_previews_without_executing(self, client):
        from perception.voice_context import context

        context.clear()
        context.record("Open Chrome", application="chrome", succeeded=True)
        body = client.post(
            "/api/perception/context/resolve", json={"command": "do that again"}
        ).json()
        assert body["text"] == "Open Chrome"
        assert body["used_context"] is True
        context.clear()
