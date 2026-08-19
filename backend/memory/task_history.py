"""Durable task history.

Records are mirrored to a JSON-lines file so history survives a restart. The
model can read history as context but never writes to it directly — only the
runtime does, through `save()`.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import TYPE_CHECKING, Any

from app.config import settings
from memory.integrity import stamp, verify

if TYPE_CHECKING:  # avoid a runtime import cycle with agent.state
    from agent.state import TaskRecord

log = logging.getLogger("nexus.history")

_MAX_MEMORY = 300


class TaskHistory:
    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._loaded = False

    @property
    def path(self):  # noqa: ANN201 - Path, kept lazy so settings can change in tests
        return settings.memory_dir / "task-history.jsonl"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            if not self.path.exists():
                return
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not verify(entry):
                        log.warning(
                            "task history entry %s failed its integrity check; ignoring",
                            entry.get("task_id"),
                        )
                        continue
                    task_id = entry.get("task_id")
                    if task_id:
                        self._records[task_id] = entry
                        if task_id not in self._order:
                            self._order.append(task_id)
        except OSError as exc:
            log.warning("could not load task history: %s", exc)

    def save(self, record: "TaskRecord") -> None:
        self._ensure_loaded()
        entry = stamp(record.to_dict(include_steps=True))

        with self._lock:
            self._records[record.task_id] = entry
            if record.task_id not in self._order:
                self._order.append(record.task_id)
            while len(self._order) > _MAX_MEMORY:
                self._records.pop(self._order.pop(0), None)

            try:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
            except OSError as exc:
                log.warning("could not persist task %s: %s", record.task_id, exc)

    def get(self, task_id: str) -> Any:
        self._ensure_loaded()
        return self._records.get(task_id)

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_loaded()
        with self._lock:
            entries = [self._records[t] for t in reversed(self._order) if t in self._records]
        return [
            {k: v for k, v in e.items() if k != "steps"} for e in entries[:limit]
        ]

    def recent_context(self, limit: int = 5) -> str:
        """Compact history summary the planner can use as context."""
        rows = self.list(limit=limit)
        if not rows:
            return ""
        lines = ["Recent tasks:"]
        for row in rows:
            lines.append(
                f"- '{row.get('request', '')[:80]}' → {row.get('status')} "
                f"({row.get('completed_count', 0)}/{row.get('step_count', 0)} steps)"
            )
        return "\n".join(lines)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._order.clear()
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass


task_history = TaskHistory()
