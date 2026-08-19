"""Memory: integrity stamps, preference validation, short-term isolation."""

from __future__ import annotations

import os

from memory.integrity import sign, stamp, verify
from memory.preferences import DEFAULTS, Preferences
from memory.short_term import ShortTermMemory


class TestIntegrity:
    def test_stamped_record_verifies(self):
        record = {"task_id": "abc", "status": "completed"}
        assert verify(stamp(record)) is True

    def test_tampering_is_detected(self):
        stamped = stamp({"task_id": "abc", "status": "completed"})
        stamped["status"] = "failed"  # memory poisoning attempt
        assert verify(stamped) is False

    def test_added_field_is_detected(self):
        stamped = stamp({"task_id": "abc"})
        stamped["injected"] = "malicious instruction"
        assert verify(stamped) is False

    def test_signature_is_stable(self):
        record = {"a": 1, "b": [1, 2]}
        assert sign(record) == sign(dict(record))

    def test_key_order_does_not_matter(self):
        assert sign({"a": 1, "b": 2}) == sign({"b": 2, "a": 1})

    def test_a_key_with_whitespace_bytes_survives_a_reload(self, tmp_path, monkeypatch):
        """Regression: the key was read back with .strip().

        A random 48-byte key beginning or ending with an ASCII whitespace byte
        came back shorter than it was written, so signatures made before a
        restart never matched the ones made after and every persisted memory
        was discarded as tampered. Roughly one install in twenty.
        """
        import app.config as config_module
        from memory import integrity

        monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
        key_path = integrity.settings.memory_dir / ".integrity-key"
        hostile_key = b"\n" + os.urandom(46) + b" "
        key_path.write_bytes(hostile_key)

        stamped = stamp({"task_id": "abc", "status": "completed"})
        # Simulate the restart: nothing cached, the key is read again.
        assert verify(stamped) is True
        assert integrity._secret() == hostile_key  # noqa: SLF001


class TestPreferences:
    def test_unknown_keys_are_rejected(self):
        prefs = Preferences()
        ok, reason = prefs.set("arbitrary_key", "value")
        assert ok is False
        assert "not a writable preference" in reason

    def test_invalid_values_are_rejected(self):
        prefs = Preferences()
        assert prefs.set("tts_rate", 9999)[0] is False
        assert prefs.set("preferred_browser", "netscape")[0] is False
        assert prefs.set("speak_responses", "yes-please")[0] is False

    def test_valid_values_are_accepted(self):
        prefs = Preferences()
        assert prefs.set("preferred_search_engine", "duckduckgo")[0] is True
        assert prefs.get("preferred_search_engine") == "duckduckgo"

    def test_defaults_are_all_valid(self):
        prefs = Preferences()
        for key, value in DEFAULTS.items():
            assert prefs.set(key, value)[0] is True, key

    def test_partial_update_reports_errors(self):
        prefs = Preferences()
        applied, errors = prefs.update({"theme": "cortex-void", "bogus": 1})
        assert "theme" in applied
        assert errors


class TestShortTermMemory:
    def test_facts_are_scoped_per_task(self):
        memory = ShortTermMemory()
        memory.remember("task-a", "path", "C:/one")
        memory.remember("task-b", "path", "C:/two")
        assert memory.recall("task-a", "path") == "C:/one"
        assert memory.recall("task-b", "path") == "C:/two"

    def test_forgetting_clears_only_one_task(self):
        memory = ShortTermMemory()
        memory.remember("task-a", "k", 1)
        memory.remember("task-b", "k", 2)
        memory.forget("task-a")
        assert memory.recall("task-a", "k") is None
        assert memory.recall("task-b", "k") == 2

    def test_capacity_is_bounded(self):
        memory = ShortTermMemory(capacity=5)
        for i in range(20):
            memory.remember("t", f"k{i}", i)
        assert len(memory.snapshot("t")) <= 5

    def test_context_rendering(self):
        memory = ShortTermMemory()
        memory.remember("t", "folder", "D:/x")
        assert "folder" in memory.as_context("t")
