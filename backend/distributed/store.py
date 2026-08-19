"""Distributed persistence (phase 14, step 35).

Uses the database the project already has — integrity-stamped JSON on disk, as
in `memory/task_history.py`, `workflows/store.py` and `skills/store.py` — rather
than introducing a second one, which the spec forbids. Device counts are in the
single digits and task counts in the thousands; what matters here is that a
*tampered record is refused*, not that a query is fast.

Refusal matters more for devices than for almost anything else in the system. A
device record carries `trust_state`, which decides whether that machine may be
handed work. If an attacker could flip a `PENDING` to `TRUSTED` on disk, they
would own an execution channel on the next start. So a record that fails its
integrity check is dropped entirely, and `Device.from_dict` degrades an
unreadable trust value to PENDING rather than to TRUSTED.

The spec lists six tables. They map onto four files, and the mapping is worth
stating rather than hiding:

``devices/<id>.json``     device, its capabilities and its trust state together
``heartbeats.jsonl``      append-only liveness reports
``tasks/<id>.json``       one file per in-flight remote task, rewritten as it moves
``tasks.jsonl``           append-only finished remote tasks
``task-events.jsonl``     append-only remote task lifecycle events

Capabilities and trust are *not* separate files. They have exactly the same
lifetime and the same authority as the device record, and splitting them would
create the possibility of a device whose trust file verifies while its identity
file does not — two answers to one question.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings
from distributed.models import Device, Heartbeat, RemoteTask, RemoteTaskStatus
from memory.integrity import stamp, verify

log = logging.getLogger("nexus.distributed.store")

MAX_HEARTBEAT_ROWS = 5000


def _safe(identifier: str) -> str:
    """A filename component. Never build a path from unvalidated input."""
    cleaned = "".join(c for c in identifier if c.isalnum() or c in "-_")[:64]
    return cleaned or "unnamed"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _append(path: Path, payload: dict[str, Any], lock: threading.Lock) -> None:
    with lock:
        try:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(stamp(payload), ensure_ascii=False, default=str) + "\n")
        except OSError as exc:
            log.warning("could not append to %s: %s", path.name, exc)


def _read(path: Path, limit: int, **filters: str) -> list[dict[str, Any]]:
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


class DeviceStore:
    """Device records, with their capabilities and trust state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def directory(self) -> Path:
        path = settings.data_dir / "devices" / "registry"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _path(self, device_id: str) -> Path:
        return self.directory / f"{_safe(device_id)}.json"

    def save(self, device: Device) -> bool:
        with self._lock:
            try:
                self._path(device.device_id).write_text(
                    json.dumps(stamp(device.to_dict()), ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
            except OSError as exc:
                log.warning("could not save device %s: %s", device.device_id, exc)
                return False
        return True

    def load(self, device_id: str) -> Device | None:
        path = self._path(device_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if not verify(payload):
            # This record decides whether that machine may be sent work. If we
            # cannot prove it is the one the user approved, it does not load.
            log.error(
                "device record '%s' failed its integrity check; refusing to load it", device_id
            )
            return None
        return Device.from_dict(payload)

    def list(self) -> list[Device]:
        out: list[Device] = []
        for path in sorted(self.directory.glob("*.json")):
            device = self.load(path.stem)
            if device is not None:
                out.append(device)
        return out

    def delete(self, device_id: str) -> bool:
        with self._lock:
            try:
                path = self._path(device_id)
                existed = path.is_file()
                path.unlink(missing_ok=True)
                return existed
            except OSError:
                return False

    def clear(self) -> None:
        with self._lock:
            for path in list(self.directory.glob("*.json")):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass


class HeartbeatStore:
    """Append-only liveness history (step 7)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        directory = settings.data_dir / "devices"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / "heartbeats.jsonl"

    def record(self, heartbeat: Heartbeat) -> None:
        _append(self.path, heartbeat.to_dict(), self._lock)

    def history(self, limit: int = 100, device_id: str = "") -> list[dict[str, Any]]:
        return _read(self.path, min(limit, MAX_HEARTBEAT_ROWS), device_id=device_id)

    def clear(self) -> None:
        with self._lock:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass


class RemoteTaskStore:
    """In-flight and finished remote tasks, plus their event log."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def directory(self) -> Path:
        path = settings.data_dir / "devices" / "tasks"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def history_path(self) -> Path:
        directory = settings.data_dir / "devices"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / "tasks.jsonl"

    @property
    def events_path(self) -> Path:
        directory = settings.data_dir / "devices"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / "task-events.jsonl"

    def _path(self, task_id: str) -> Path:
        return self.directory / f"{_safe(task_id)}.json"

    def save(self, task: RemoteTask) -> bool:
        """Checkpoint a task. Called on every status change."""
        with self._lock:
            try:
                self._path(task.task_id).write_text(
                    json.dumps(stamp(task.to_dict()), ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
            except OSError as exc:
                log.warning("could not checkpoint remote task %s: %s", task.task_id, exc)
                return False
        return True

    def load(self, task_id: str) -> RemoteTask | None:
        path = self._path(task_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not verify(payload):
            log.warning("remote task %s failed its integrity check; ignoring", task_id)
            return None
        return RemoteTask.from_dict(payload)

    def active(self) -> list[RemoteTask]:
        out: list[RemoteTask] = []
        for path in sorted(self.directory.glob("*.json")):
            task = self.load(path.stem)
            if task is not None and not task.status.terminal:
                out.append(task)
        return out

    def finish(self, task: RemoteTask) -> None:
        """Move a settled task into history and drop its live checkpoint.

        `output` is *not* written to history. A remote result is produced on
        another machine and could contain anything the target device read —
        page text, file contents, a screenshot path. Persisting it here would
        put that into a log a later phase might feed to a model. The shape is
        kept; the content goes back to the caller in memory only.
        """
        payload = task.to_dict()
        payload["output"] = {}
        payload["output_keys"] = sorted(str(k) for k in task.output)[:40]

        _append(self.history_path, payload, self._lock)
        with self._lock:
            try:
                self._path(task.task_id).unlink(missing_ok=True)
            except OSError:
                pass

    def history(
        self, limit: int = 100, device_id: str = "", task_id: str = ""
    ) -> list[dict[str, Any]]:
        rows = _read(self.history_path, limit * 4 if device_id else limit, task_id=task_id)
        if device_id:
            rows = [
                r
                for r in rows
                if r.get("target_device") == device_id or r.get("source_device") == device_id
            ]
        return rows[-limit:]

    def record_event(
        self, task_id: str, event: str, *, device_id: str = "", detail: str = ""
    ) -> None:
        _append(
            self.events_path,
            {
                "task_id": task_id,
                "device_id": device_id,
                "event": event,
                "detail": detail[:300],
                "at": _now(),
            },
            self._lock,
        )

    def events(self, limit: int = 100, task_id: str = "") -> list[dict[str, Any]]:
        return _read(self.events_path, limit, task_id=task_id)

    def sweep(self) -> list[RemoteTask]:
        """Startup: tasks the previous process did not settle.

        Marked WAITING_FOR_DEVICE where the state model allows it and never
        re-dispatched automatically. A remote task that was mid-flight when this
        process died may well have *completed* on the target; replaying it would
        repeat a side effect on somebody else's computer (steps 26, 40).
        """
        interrupted: list[RemoteTask] = []
        for task in self.active():
            if task.status in {
                RemoteTaskStatus.DISPATCHING,
                RemoteTaskStatus.RUNNING,
                RemoteTaskStatus.VERIFYING,
            }:
                moved, _ = task.transition(RemoteTaskStatus.WAITING_FOR_DEVICE)
                if not moved:
                    task.status = RemoteTaskStatus.WAITING_FOR_DEVICE
                task.error = (
                    "interrupted by a shutdown or crash; its outcome on the target device is "
                    "unknown, so resuming is your decision"
                )
                self.save(task)
                interrupted.append(task)
        return interrupted

    def clear(self) -> None:
        with self._lock:
            for path in list(self.directory.glob("*.json")):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            for path in (self.history_path, self.events_path):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass


devices = DeviceStore()
heartbeats = HeartbeatStore()
tasks = RemoteTaskStore()
