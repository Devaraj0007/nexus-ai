"""Skill persistence (phase 13, step 21).

Follows the pattern the rest of the project already uses — integrity-stamped
JSON on disk, as in `memory/task_history.py`, `agent/checkpoint.py` and
`workflows/store.py` — rather than introducing a database, per the spec's
instruction not to unless required. It is not required: skill counts are in the
dozens, and a *tampered record being refused* matters far more here than query
speed.

Refusal matters more here than anywhere else in the system. A skill record
carries the `trust` field that decides whether that skill's Python is imported.
If an attacker could edit `trust` to `trusted` on disk, they would have arbitrary
code execution on the next start. So a record that fails its integrity check is
dropped, and `SkillRecord.from_dict` degrades an unrecognised trust value to
UNKNOWN rather than to TRUSTED.

Four stores, matching the spec's tables:

``skills``       one file per skill, holding the record and its version history
``executions``   one file per in-flight run
``history``      append-only finished executions
``events``       append-only lifecycle events (installed, enabled, …)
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
from skills.models import SkillRecord, SkillResult, SkillStatus

log = logging.getLogger("nexus.skills.store")

MAX_HISTORY_ROWS = 2000


def _safe(identifier: str) -> str:
    """A filename component. Never build a path from unvalidated input."""
    cleaned = "".join(c for c in identifier if c.isalnum() or c in "-_")[:64]
    return cleaned or "unnamed"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class SkillStore:
    """Installed skills, with every version kept for rollback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def directory(self) -> Path:
        path = settings.data_dir / "skills" / "installed"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _path(self, skill_id: str) -> Path:
        return self.directory / f"{_safe(skill_id)}.json"

    def save(self, record: SkillRecord) -> bool:
        with self._lock:
            try:
                self._path(record.skill_id).write_text(
                    json.dumps(stamp(record.to_dict()), ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
            except OSError as exc:
                log.warning("could not save skill %s: %s", record.skill_id, exc)
                return False
        return True

    def load(self, skill_id: str) -> SkillRecord | None:
        path = self._path(skill_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if not verify(payload):
            # This record decides whether that skill's code is imported. If we
            # cannot prove it is the one the user approved, it does not load.
            log.error(
                "skill record '%s' failed its integrity check; refusing to load it", skill_id
            )
            return None
        return SkillRecord.from_dict(payload)

    def list(self) -> list[SkillRecord]:
        out: list[SkillRecord] = []
        for path in sorted(self.directory.glob("*.json")):
            record = self.load(path.stem)
            if record is not None and record.status is not SkillStatus.REMOVED:
                out.append(record)
        return out

    def delete(self, skill_id: str) -> bool:
        with self._lock:
            try:
                path = self._path(skill_id)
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


class ExecutionStore:
    """Skill execution history and lifecycle events (steps 21, 22)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def directory(self) -> Path:
        path = settings.data_dir / "skills"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def history_path(self) -> Path:
        return self.directory / "executions.jsonl"

    @property
    def events_path(self) -> Path:
        return self.directory / "events.jsonl"

    def record_execution(self, result: SkillResult) -> None:
        """Append one finished execution.

        `SkillResult.output` is skill-authored and could contain anything, so it
        is *not* written here — only the shape of what happened. The full output
        goes back to the caller in memory; persisting it would put arbitrary
        extracted page text into a log that a later phase might feed to a model.
        """
        payload = {
            "execution_id": result.execution_id,
            "skill_id": result.skill_id,
            "skill_version": result.skill_version,
            "status": result.status,
            "error_code": result.error_code.value if result.error_code else None,
            "errors": [e[:200] for e in result.errors],
            "duration_ms": result.duration_ms,
            "tool_calls": [t.to_dict() for t in result.tool_calls],
            "verification": result.verification,
            "output_keys": sorted(str(k) for k in result.output)[:40],
            "started_at": result.started_at,
            "finished_at": result.finished_at,
        }
        self._append(self.history_path, payload)

    def record_event(self, skill_id: str, event: str, detail: str = "") -> None:
        self._append(
            self.events_path,
            {"skill_id": skill_id, "event": event, "detail": detail[:300], "at": _now()},
        )

    def _append(self, path: Path, payload: dict[str, Any]) -> None:
        with self._lock:
            try:
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(stamp(payload), ensure_ascii=False, default=str) + "\n")
            except OSError as exc:
                log.warning("could not append to %s: %s", path.name, exc)

    def _read(self, path: Path, limit: int, skill_id: str = "") -> list[dict[str, Any]]:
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
                    if skill_id and entry.get("skill_id") != skill_id:
                        continue
                    rows.append(entry)
        except OSError as exc:
            log.warning("could not read %s: %s", path.name, exc)
        return rows[-limit:]

    def history(self, limit: int = 100, skill_id: str = "") -> list[dict[str, Any]]:
        return self._read(self.history_path, limit, skill_id)

    def events(self, limit: int = 100, skill_id: str = "") -> list[dict[str, Any]]:
        return self._read(self.events_path, limit, skill_id)

    def clear(self) -> None:
        with self._lock:
            for path in (self.history_path, self.events_path):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass


skills = SkillStore()
executions = ExecutionStore()
