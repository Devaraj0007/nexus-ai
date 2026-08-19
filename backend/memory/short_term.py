"""Short-term working memory for the current task.

Deliberately small and volatile: facts learned during a task (which window was
focused, which path was created) that later steps may need. Cleared when the
task ends so nothing leaks between tasks.
"""

from __future__ import annotations

import threading
from typing import Any


class ShortTermMemory:
    def __init__(self, capacity: int = 40) -> None:
        self._facts: dict[str, dict[str, Any]] = {}
        self._capacity = capacity
        self._lock = threading.Lock()

    def remember(self, task_id: str, key: str, value: Any) -> None:
        with self._lock:
            bucket = self._facts.setdefault(task_id, {})
            if len(bucket) >= self._capacity:
                bucket.pop(next(iter(bucket)))
            bucket[key] = value

    def recall(self, task_id: str, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._facts.get(task_id, {}).get(key, default)

    def snapshot(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._facts.get(task_id, {}))

    def as_context(self, task_id: str) -> str:
        facts = self.snapshot(task_id)
        if not facts:
            return ""
        lines = [f"- {k}: {str(v)[:150]}" for k, v in facts.items()]
        return "Known so far:\n" + "\n".join(lines)

    def forget(self, task_id: str) -> None:
        with self._lock:
            self._facts.pop(task_id, None)

    def clear(self) -> None:
        with self._lock:
            self._facts.clear()


short_term = ShortTermMemory()
