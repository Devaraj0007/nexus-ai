"""Task checkpoints and crash recovery (phase 10.12 / 10.13).

A task that was executing when the process died leaves the desktop in an
unknown state. The dangerous instinct is to pick up where it left off; the
phase is explicit that Nexus must never automatically replay potentially
dangerous actions after a crash, and this module is built around that.

So recovery here is *reporting*, not resumption:

1. While a task runs, its progress is checkpointed after each settled step.
2. On startup, any checkpoint still marked ``running`` describes a task that
   was interrupted — the process did not get to clear it.
3. Those tasks are marked interrupted and offered to the user. **Resuming is
   always the user's decision**, and only ever restarts from the next
   un-attempted step, never mid-gesture.

A checkpoint holds the plan and which steps settled. It deliberately does not
hold the world the plan assumed: the machine has moved since the crash, and a
resumed task re-observes rather than trusting a snapshot from before it.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings
from memory.integrity import stamp, verify

log = logging.getLogger("nexus.checkpoint")

#: Only tasks with at least this many steps are worth checkpointing. A one-step
#: task cannot be resumed part-way through by definition.
MIN_STEPS_TO_CHECKPOINT = 2


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class Checkpoint:
    task_id: str
    request: str
    state: str = "running"  # running | finished | interrupted
    plan: list[dict[str, Any]] = field(default_factory=list)
    completed_indexes: list[int] = field(default_factory=list)
    failed_indexes: list[int] = field(default_factory=list)
    next_index: int = 0
    started_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    @property
    def resumable(self) -> bool:
        """Whether there is anything left that could be resumed."""
        return self.state == "interrupted" and 0 <= self.next_index < len(self.plan)

    def remaining(self) -> list[dict[str, Any]]:
        """The steps that were never attempted."""
        return self.plan[self.next_index :] if self.resumable else []

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "request": self.request,
            "state": self.state,
            "plan": self.plan,
            "completed_indexes": self.completed_indexes,
            "failed_indexes": self.failed_indexes,
            "next_index": self.next_index,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Checkpoint":
        return cls(
            task_id=str(data.get("task_id", "")),
            request=str(data.get("request", "")),
            state=str(data.get("state", "running")),
            plan=list(data.get("plan") or []),
            completed_indexes=[int(i) for i in data.get("completed_indexes", [])],
            failed_indexes=[int(i) for i in data.get("failed_indexes", [])],
            next_index=int(data.get("next_index", 0)),
            started_at=str(data.get("started_at", "")),
            updated_at=str(data.get("updated_at", "")),
        )

    def summary(self) -> str:
        done = len(self.completed_indexes)
        total = len(self.plan)
        return f'"{self.request[:60]}" — {done}/{total} steps done when it stopped'


class CheckpointStore:
    """One small signed file per in-flight task."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def directory(self) -> Path:
        path = settings.data_dir / "checkpoints"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _path(self, task_id: str) -> Path:
        # Task ids are hex from uuid4, but never build a path from unvalidated
        # input without saying why it is safe.
        safe = "".join(c for c in task_id if c.isalnum() or c in "-_")[:64]
        return self.directory / f"{safe}.json"

    def write(self, checkpoint: Checkpoint) -> None:
        checkpoint.updated_at = _now()
        with self._lock:
            try:
                self._path(checkpoint.task_id).write_text(
                    json.dumps(stamp(checkpoint.to_dict()), ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
            except OSError as exc:
                log.debug("could not write checkpoint %s: %s", checkpoint.task_id, exc)

    def read(self, task_id: str) -> Checkpoint | None:
        path = self._path(task_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not verify(data):
            log.warning("checkpoint %s failed its integrity check; ignoring", task_id)
            return None
        return Checkpoint.from_dict(data)

    def clear(self, task_id: str) -> None:
        """Called when a task reaches a terminal state — it did not crash."""
        with self._lock:
            try:
                self._path(task_id).unlink(missing_ok=True)
            except OSError:
                pass

    def all(self) -> list[Checkpoint]:
        found: list[Checkpoint] = []
        for path in sorted(self.directory.glob("*.json")):
            checkpoint = self.read(path.stem)
            if checkpoint is not None:
                found.append(checkpoint)
        return found

    def sweep(self) -> list[Checkpoint]:
        """Startup: any checkpoint still `running` belongs to a crashed task.

        Marks them interrupted and returns them for the user to decide about.
        Nothing is resumed here — that is the whole point.
        """
        interrupted: list[Checkpoint] = []
        for checkpoint in self.all():
            if checkpoint.state != "running":
                continue
            checkpoint.state = "interrupted"
            self.write(checkpoint)
            interrupted.append(checkpoint)
            log.warning("task %s was interrupted: %s", checkpoint.task_id, checkpoint.summary())
        return interrupted

    def clear_all(self) -> int:
        count = 0
        for path in list(self.directory.glob("*.json")):
            try:
                path.unlink(missing_ok=True)
                count += 1
            except OSError:
                pass
        return count


checkpoints = CheckpointStore()


def record_progress(
    *,
    task_id: str,
    request: str,
    plan: list[dict[str, Any]],
    completed: list[dict[str, Any]],
    failed: list[dict[str, Any]],
    next_index: int,
) -> None:
    """Checkpoint a running task. Cheap enough to call after every step."""
    if len(plan) < MIN_STEPS_TO_CHECKPOINT:
        return
    checkpoints.write(
        Checkpoint(
            task_id=task_id,
            request=request,
            state="running",
            plan=plan,
            completed_indexes=[int(s.get("index", -1)) for s in completed],
            failed_indexes=[int(s.get("index", -1)) for s in failed],
            next_index=next_index,
        )
    )
