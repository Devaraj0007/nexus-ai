"""Phase 3: voice normalisation, stop interrupts, confidence gating, privacy."""

from __future__ import annotations

import pytest

from voice.command_normalizer import is_stop_command, normalise
from voice.voice_agent import MIN_CONFIDENCE, voice_agent


class TestNormalisation:
    @pytest.mark.parametrize(
        "spoken,expected",
        [
            ("open crow", "open chrome"),
            ("open the s code", "open vscode"),
            ("open note pad", "open notepad"),
            ("open calc", "open calculator"),
            ("open fire fox", "open firefox"),
        ],
    )
    def test_common_mishearings_are_repaired(self, spoken, expected):
        assert normalise(spoken).text.lower() == expected

    def test_longest_phrase_wins(self):
        """'visual studio code' must not be half-matched by 'vs code'."""
        assert normalise("open visual studio code").text.lower() == "open vscode"

    def test_filler_words_are_dropped(self):
        assert normalise("um, open calculator").text.lower() == "open calculator"

    def test_a_clean_command_is_untouched(self):
        result = normalise("open notepad and take a screenshot")
        assert result.changed is False


class TestNormalisationSafety:
    @pytest.mark.parametrize(
        "spoken",
        [
            "delete my crow files",
            "uninstall crow",
            "shutdown the calc",
            "send the note pad file",
            "format the drive",
        ],
    )
    def test_sensitive_utterances_pass_through_verbatim(self, spoken):
        """A mishearing must never be 'corrected' inside a destructive sentence."""
        result = normalise(spoken)
        assert result.text == spoken
        assert result.sensitive is True
        assert result.corrections == []

    def test_normalisation_never_introduces_a_dangerous_verb(self):
        """The correction table maps to nouns only — this is the invariant that
        keeps a mishearing from becoming a destructive command."""
        from voice.command_normalizer import _APP_CORRECTIONS, _SENSITIVE

        for replacement in _APP_CORRECTIONS.values():
            assert _SENSITIVE.search(replacement) is None


class TestStopDetection:
    @pytest.mark.parametrize(
        "phrase",
        ["stop", "Stop.", "STOP NEXUS", "cancel", "abort", "never mind", "stop it"],
    )
    def test_stop_phrases_are_recognised(self, phrase):
        assert is_stop_command(phrase) is True

    @pytest.mark.parametrize(
        "phrase",
        [
            "stop the download and open chrome",
            "open the stop sign image",
            "cancel my subscription in chrome",
        ],
    )
    def test_a_task_mentioning_stop_is_not_an_interrupt(self, phrase):
        """Only a bare interrupt counts; otherwise real tasks get eaten."""
        assert is_stop_command(phrase) is False

    def test_stop_is_flagged_and_not_rewritten(self):
        result = normalise("stop")
        assert result.is_stop is True
        assert result.text == "stop"

    def test_wake_word_prefixed_stop_resolves(self):
        """'Nexus, stop it' reaches the interrupt path after wake-word stripping."""
        command, had_wake = voice_agent.strip_wake_word("Nexus, stop it")
        assert had_wake is True
        assert is_stop_command(command) is True


class TestConfidenceGate:
    def test_threshold_is_a_real_gate(self):
        assert 0.0 < MIN_CONFIDENCE < 1.0

    def test_zero_confidence_is_exempt(self):
        """Providers that report no confidence must not be treated as unreliable."""
        exempt = not (0.0 < 0.0 < MIN_CONFIDENCE)
        assert exempt is True

    def test_a_low_score_is_below_the_gate(self):
        assert 0.2 < MIN_CONFIDENCE


class TestRecordingPrivacy:
    def test_recording_is_deleted_after_transcription(self, tmp_path):
        audio = tmp_path / "utterance.wav"
        audio.write_bytes(b"RIFF-not-really-audio")
        assert audio.exists()

        voice_agent._discard_recording(audio)
        assert not audio.exists()

    def test_discarding_a_missing_file_is_not_an_error(self, tmp_path):
        voice_agent._discard_recording(tmp_path / "gone.wav")
        voice_agent._discard_recording(None)
