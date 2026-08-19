"""The task queue.

Until now a second request while one was running got a flat refusal. That was
the right *safety* answer and the wrong *product* answer: two tasks cannot drive
the desktop at once, but the user should not have to wait at the keyboard to
type the next one.

So this queue serialises rather than parallelises. Exactly one task executes at
a time — the constraint has not moved, because two agents fighting over the
foreground window is still the failure it always was. What changes is that the
others wait their turn instead of being thrown away.

Ordering is priority first, then arrival. A monotonically increasing sequence
number breaks ties, so equal-priority tasks run in submission order and a task
cannot be starved by a later one at the same level.
"""

from __future__ import annotations

import itertools
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, IntEnum
from typing import Any


class Priority(IntEnum):
    LOW = 0
    NORMAL = 1
    HIGH = 2
    URGENT = 3

    @classmethod
    def parse(cls, value: Any) -> "Priority":
        """Accept a name, a number, or nonsense (which becomes NORMAL)."""
        if isinstance(value, Priority):
            return value
        if isinstance(value, int) and value in {int(p) for p in cls}:
            return cls(value)
        try:
            return cls[str(value).strip().upper()]
        except (KeyError, AttributeError):
            return cls.NORMAL

    @property
    def label(self) -> str:
        return self.name.lower()


class QueueState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    DONE = "done"
    CANCELLED = "cancelled"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class QueuedTask:
    task_id: str
    request: str
    source: str = "text"
    priority: Priority = Priority.NORMAL
    state: QueueState = QueueState.QUEUED
    sequence: int = 0
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    attempts: int = 0

    @property
    def waiting(self) -> bool:
        return self.state is QueueState.QUEUED

    def touch(self) -> None:
        self.updated_at = _now()

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "request": self.request,
            "source": self.source,
            "priority": self.priority.label,
            "state": self.state.value,
            "sequence": self.sequence,
            "attempts": self.attempts,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class TaskQueue:
    """Priority-ordered, single-consumer. Thread-safe for the API's benefit."""

    def __init__(self) -> None:
        self._tasks: dict[str, QueuedTask] = {}
        self._counter = itertools.count()
        self._lock = threading.Lock()

    # -- submission ------------------------------------------------------
    def submit(
        self,
        request: str,
        *,
        source: str = "text",
        priority: Priority | str | int = Priority.NORMAL,
        task_id: str | None = None,
    ) -> QueuedTask:
        task = QueuedTask(
            task_id=task_id or uuid.uuid4().hex[:12],
            request=request,
            source=source,
            priority=Priority.parse(priority),
            sequence=next(self._counter),
        )
        with self._lock:
            self._tasks[task.task_id] = task
        return task

    # -- consumption -----------------------------------------------------
    def peek(self) -> QueuedTask | None:
        """The task that would run next, without claiming it."""
        with self._lock:
            return self._next_locked()

    def claim(self) -> QueuedTask | None:
        """Take the next runnable task and mark it running."""
        with self._lock:
            task = self._next_locked()
            if task is None:
                return None
            task.state = QueueState.RUNNING
            task.attempts += 1
            task.touch()
            return task

    def _next_locked(self) -> QueuedTask | None:
        candidates = [t for t in self._tasks.values() if t.waiting]
        if not candidates:
            return None
        # Highest priority first, then oldest submission.
        return min(candidates, key=lambda t: (-int(t.priority), t.sequence))

    def finish(self, task_id: str, *, state: QueueState = QueueState.DONE) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task.state = state
                task.touch()

    # -- control ---------------------------------------------------------
    def pause(self, task_id: str) -> bool:
        """Hold a queued task back. A running task cannot be paused — stopping
        automation mid-gesture is a cancel, not a pause."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.state is not QueueState.QUEUED:
                return False
            task.state = QueueState.PAUSED
            task.touch()
            return True

    def resume(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.state is not QueueState.PAUSED:
                return False
            task.state = QueueState.QUEUED
            task.touch()
            return True

    def cancel(self, task_id: str) -> bool:
        """Drop a task that has not started. Returns False for a running task —
        the runtime owns that, because it has automation to unwind."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.state in {QueueState.RUNNING, QueueState.DONE}:
                return False
            task.state = QueueState.CANCELLED
            task.touch()
            return True

    def prioritise(self, task_id: str, priority: Priority | str | int) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.state not in {QueueState.QUEUED, QueueState.PAUSED}:
                return False
            task.priority = Priority.parse(priority)
            task.touch()
            return True

    def retry(self, task_id: str) -> QueuedTask | None:
        """Requeue a finished task as a new entry, keeping the original intact."""
        with self._lock:
            original = self._tasks.get(task_id)
            if original is None or original.state is QueueState.RUNNING:
                return None
        return self.submit(
            original.request, source=original.source, priority=original.priority
        )

    # -- inspection ------------------------------------------------------
    def get(self, task_id: str) -> QueuedTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def pending(self) -> list[QueuedTask]:
        with self._lock:
            waiting = [t for t in self._tasks.values() if t.waiting]
        return sorted(waiting, key=lambda t: (-int(t.priority), t.sequence))

    def inspect(self) -> list[dict[str, Any]]:
        with self._lock:
            tasks = list(self._tasks.values())
        tasks.sort(key=lambda t: (-int(t.priority), t.sequence))
        return [t.to_dict() for t in tasks]

    @property
    def depth(self) -> int:
        """How many tasks are waiting to run."""
        with self._lock:
            return sum(1 for t in self._tasks.values() if t.waiting)

    def clear(self) -> None:
        with self._lock:
            self._tasks.clear()


queue = TaskQueue()
