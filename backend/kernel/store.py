"""Kernel persistence (section 25).

The same storage the rest of the project uses -- integrity-stamped JSON under
`data/`, as in `memory/task_history.py`, `workflows/store.py`,
`skills/store.py` and `distributed/store.py`. No new database, and no second
copy of anything those already hold: a kernel execution that ran a workflow
stores the workflow's *execution id*, not its steps, so there is exactly one
authoritative record of what that workflow did.

    kernel/active/<id>.json   one in-flight execution, rewritten as it moves
    kernel/executions.jsonl   append-only settled executions
    kernel/events.jsonl       append-only state transitions, for auditing

An execution still marked active at startup belongs to a process that did not
finish. It is reported, never resumed: the desktop it was driving no longer
exists in the state it left, and replaying actions into it is the one thing not
to do. That rule is Phase 10's and it does not get relaxed here.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings
from memory.integrity import stamp, verify

log = logging.getLogger("nexus.kernel.store")

MAX_HISTORY_ROWS = 5000


def _safe(identifier: str) -> str:
    cleaned = "".join(c for c in identifier if c.isalnum() or c in "-_")[:64]
    return cleaned or "unnamed"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class KernelStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    # -- paths ---------------------------------------------------------
    @property
    def root(self) -> Path:
        path = settings.data_dir / "kernel"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def active_dir(self) -> Path:
        path = self.root / "active"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def history_path(self) -> Path:
        return self.root / "executions.jsonl"

    @property
    def events_path(self) -> Path:
        return self.root / "events.jsonl"

    def _path(self, execution_id: str) -> Path:
        return self.active_dir / f"{_safe(execution_id)}.json"

    # -- writes --------------------------------------------------------
    def save(self, context: Any) -> bool:
        """Checkpoint an in-flight execution."""
        payload = context.to_dict(include_timeline=True)
        with self._lock:
            try:
                self._path(context.execution_id).write_text(
                    json.dumps(stamp(payload), ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
            except OSError as exc:
                log.warning("could not checkpoint %s: %s", context.execution_id, exc)
                return False
        return True

    def finish(self, context: Any, result: Any) -> None:
        """Move a settled execution from active to history."""
        row = {
            **result.to_dict(),
            "source": context.source,
            "user_id": context.user_id,
            "timings": context.timings.to_dict(),
            "settled_at": _now(),
        }
        self._append(self.history_path, row)
        with self._lock:
            try:
                self._path(context.execution_id).unlink(missing_ok=True)
            except OSError as exc:
                log.debug("could not clear active record %s: %s", context.execution_id, exc)
        self._trim(self.history_path)

    def record_event(
        self, execution_id: str, event: str, *, state: str = "", detail: str = ""
    ) -> None:
        self._append(
            self.events_path,
            {
                "execution_id": execution_id,
                "event": event,
                "state": state,
                "detail": detail[:300],
                "at": _now(),
            },
        )

    def _append(self, path: Path, payload: dict[str, Any]) -> None:
        with self._lock:
            try:
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(stamp(payload), ensure_ascii=False, default=str) + "\n")
            except OSError as exc:
                log.warning("could not append to %s: %s", path.name, exc)

    def _trim(self, path: Path) -> None:
        """Keep the history bounded without losing its ordering."""
        try:
            if not path.is_file():
                return
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) <= MAX_HISTORY_ROWS:
                return
            with self._lock:
                path.write_text(
                    "\n".join(lines[-MAX_HISTORY_ROWS:]) + "\n", encoding="utf-8"
                )
        except OSError as exc:
            log.debug("could not trim %s: %s", path.name, exc)

    # -- reads ---------------------------------------------------------
    def load(self, execution_id: str) -> dict[str, Any] | None:
        path = self._path(execution_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not verify(payload):
            log.warning("kernel record %s failed its integrity check", execution_id)
            return None
        return payload

    def history(self, limit: int = 50, **filters: str) -> list[dict[str, Any]]:
        rows = self._read(self.history_path, limit=max(limit, 1), **filters)
        rows.reverse()
        return rows

    def find(self, execution_id: str) -> dict[str, Any] | None:
        """An execution wherever it lives: still active, or in history."""
        active = self.load(execution_id)
        if active is not None:
            return active
        for row in self._read(self.history_path, limit=MAX_HISTORY_ROWS):
            if row.get("execution_id") == execution_id:
                return row
        return None

    def events(self, limit: int = 100, execution_id: str = "") -> list[dict[str, Any]]:
        return self._read(self.events_path, limit=limit, execution_id=execution_id)

    def _read(self, path: Path, *, limit: int, **filters: str) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not verify(entry):
                        continue
                    if any(value and entry.get(key) != value for key, value in filters.items()):
                        continue
                    rows.append(entry)
        except OSError as exc:
            log.warning("could not read %s: %s", path.name, exc)
        return rows[-limit:]

    # -- restart recovery ----------------------------------------------
    def sweep(self) -> list[dict[str, Any]]:
        """Records left active by a previous process. Reported, not resumed."""
        stranded: list[dict[str, Any]] = []
        for path in sorted(self.active_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not verify(payload):
                continue
            payload["interrupted"] = True
            stranded.append(payload)
            row = {
                "execution_id": payload.get("execution_id", ""),
                "status": "INTERRUPTED",
                "goal": payload.get("plan", {}).get("goal", ""),
                "state": payload.get("state", ""),
                "kind": payload.get("kind", ""),
                "device": payload.get("device", "local"),
                "errors": ["the process ended before this execution settled"],
                "settled_at": _now(),
            }
            self._append(self.history_path, row)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        return stranded

    def clear(self) -> None:
        """Used by the tests. Never called by the running system."""
        with self._lock:
            for path in list(self.active_dir.glob("*.json")):
                path.unlink(missing_ok=True)
            self.history_path.unlink(missing_ok=True)
            self.events_path.unlink(missing_ok=True)


store = KernelStore()
