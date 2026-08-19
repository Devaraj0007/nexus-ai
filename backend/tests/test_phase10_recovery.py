"""Phase 10.12 / 10.13 / 10.18: checkpointing, crash recovery, versioning.

The behaviour under test is mostly a refusal: after a crash, Nexus must *not*
pick up where it left off. Every test that looks like it is checking a missing
feature is checking that deliberate absence.
"""

from __future__ import annotations

import json

import pytest

import app.config as config_module
from agent.checkpoint import (
    MIN_STEPS_TO_CHECKPOINT,
    Checkpoint,
    CheckpointStore,
    record_progress,
)
from app.version import VERSION, build_info, user_agent


@pytest.fixture
def store(tmp_path, monkeypatch) -> CheckpointStore:
    monkeypatch.setattr(config_module, "DATA_DIR", tmp_path / "data")
    return CheckpointStore()


def a_plan(n: int = 3) -> list[dict]:
    return [{"tool": f"tool_{i}", "parameters": {}, "description": f"step {i}"} for i in range(n)]


class TestCheckpointRoundTrip:
    def test_write_then_read(self, store):
        store.write(Checkpoint(task_id="t1", request="do a thing", plan=a_plan()))
        loaded = store.read("t1")
        assert loaded is not None
        assert loaded.request == "do a thing"
        assert len(loaded.plan) == 3

    def test_reading_an_unknown_task_is_none(self, store):
        assert store.read("nope") is None

    def test_clear_removes_it(self, store):
        store.write(Checkpoint(task_id="t1", request="x", plan=a_plan()))
        store.clear("t1")
        assert store.read("t1") is None

    def test_a_tampered_checkpoint_is_ignored(self, store):
        store.write(Checkpoint(task_id="t1", request="safe", plan=a_plan()))
        path = store.directory / "t1.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["request"] = "delete everything"
        path.write_text(json.dumps(data), encoding="utf-8")

        assert store.read("t1") is None

    def test_a_corrupt_file_is_ignored_not_raised(self, store):
        (store.directory / "broken.json").write_text("{not json", encoding="utf-8")
        assert store.read("broken") is None
        assert store.all() == []

    def test_task_ids_cannot_escape_the_directory(self, store):
        """The id becomes a filename, so it is sanitised before it is used."""
        store.write(Checkpoint(task_id="../../evil", request="x", plan=a_plan()))
        assert not (store.directory.parent.parent / "evil.json").exists()
        assert list(store.directory.glob("*.json"))


class TestCrashRecovery:
    def test_a_running_checkpoint_becomes_interrupted(self, store):
        store.write(Checkpoint(task_id="t1", request="x", plan=a_plan(), state="running"))
        interrupted = store.sweep()
        assert [c.task_id for c in interrupted] == ["t1"]
        assert store.read("t1").state == "interrupted"

    def test_a_finished_checkpoint_is_left_alone(self, store):
        store.write(Checkpoint(task_id="t1", request="x", plan=a_plan(), state="finished"))
        assert store.sweep() == []

    def test_sweeping_twice_does_not_re_report(self, store):
        store.write(Checkpoint(task_id="t1", request="x", plan=a_plan(), state="running"))
        assert len(store.sweep()) == 1
        assert store.sweep() == []

    def test_nothing_is_resumed_automatically(self, store):
        """Sweep reports; it never executes. The whole point of 10.12."""
        store.write(Checkpoint(task_id="t1", request="x", plan=a_plan(), state="running"))
        interrupted = store.sweep()
        # A checkpoint is data. There is no execute path on it at all.
        assert not hasattr(interrupted[0], "resume")
        assert not hasattr(store, "resume")

    def test_remaining_steps_start_after_the_last_attempt(self, store):
        checkpoint = Checkpoint(
            task_id="t1", request="x", plan=a_plan(4), state="running", next_index=2
        )
        store.write(checkpoint)
        recovered = store.sweep()[0]
        assert recovered.resumable
        assert [s["tool"] for s in recovered.remaining()] == ["tool_2", "tool_3"]

    def test_a_task_that_finished_its_plan_is_not_resumable(self, store):
        store.write(
            Checkpoint(task_id="t1", request="x", plan=a_plan(2), state="running", next_index=2)
        )
        assert not store.sweep()[0].resumable

    def test_the_summary_says_how_far_it_got(self, store):
        checkpoint = Checkpoint(
            task_id="t1", request="search for jobs", plan=a_plan(3), completed_indexes=[0, 1]
        )
        assert "2/3" in checkpoint.summary()


class TestProgressRecording:
    def test_short_plans_are_not_checkpointed(self, store):
        """A one-step task cannot be resumed part-way through by definition."""
        record_progress(
            task_id="t1", request="x", plan=a_plan(1), completed=[], failed=[], next_index=0
        )
        assert store.read("t1") is None

    def test_longer_plans_are(self, store):
        record_progress(
            task_id="t1",
            request="x",
            plan=a_plan(MIN_STEPS_TO_CHECKPOINT),
            completed=[{"index": 0}],
            failed=[],
            next_index=1,
        )
        loaded = store.read("t1")
        assert loaded is not None
        assert loaded.completed_indexes == [0]
        assert loaded.next_index == 1

    def test_failed_steps_are_recorded_separately(self, store):
        record_progress(
            task_id="t1",
            request="x",
            plan=a_plan(3),
            completed=[{"index": 0}],
            failed=[{"index": 1}],
            next_index=1,
        )
        loaded = store.read("t1")
        assert loaded.completed_indexes == [0]
        assert loaded.failed_indexes == [1]


class TestVersioning:
    def test_semantic_version(self):
        parts = VERSION.split(".")
        assert len(parts) == 3
        assert all(p.isdigit() for p in parts)

    def test_build_info_is_complete(self):
        info = build_info().to_dict()
        for key in ("name", "version", "python", "platform", "built_at"):
            assert info[key], f"{key} is empty"

    def test_build_info_carries_no_secret(self):
        assert "nvapi-" not in json.dumps(build_info().to_dict())

    def test_the_app_reports_the_same_version(self):
        from app.main import app

        assert app.version == VERSION

    def test_user_agent_identifies_nexus(self):
        assert user_agent().startswith(f"Nexus/{VERSION}")
