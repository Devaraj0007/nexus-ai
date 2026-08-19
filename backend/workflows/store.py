"""Workflow persistence (phase 12, steps 18, 25, 43).

The existing project stores structured data as integrity-stamped JSON on disk
(`memory/task_history.py`, `agent/checkpoint.py`, `memory/semantic_memory.py`).
This follows that pattern rather than introducing a database, per the spec's
instruction not to add one unless required — and it is not required: workflow
counts are in the dozens, and a tampered definition being *rejected* matters far
more here than query performance.

Three stores, deliberately separate:

``definitions``   one file per workflow, holding every version
``executions``    one file per run, rewritten as it progresses
``history``       an append-only log of finished runs

Definitions are signed. A workflow definition is an instruction set that will be
executed unattended on a schedule, so a silently edited one is the highest-value
tampering target in the system: an unverifiable definition is refused, not run.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from app.config import settings
from memory.integrity import stamp, verify
from workflows.models import ExecutionState, Workflow, WorkflowExecution

log = logging.getLogger("nexus.workflows.store")


def _safe(identifier: str) -> str:
    """A filename component. Never build a path from unvalidated input."""
    cleaned = "".join(c for c in identifier if c.isalnum() or c in "-_")[:64]
    return cleaned or "unnamed"


class WorkflowStore:
    """Definitions, with every version kept."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def directory(self) -> Path:
        path = settings.data_dir / "workflows" / "definitions"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _path(self, workflow_id: str) -> Path:
        return self.directory / f"{_safe(workflow_id)}.json"

    def save(self, workflow: Workflow) -> bool:
        """Persist a version. Existing versions are kept, never overwritten."""
        with self._lock:
            path = self._path(workflow.workflow_id)
            versions: dict[str, Any] = {}
            if path.is_file():
                try:
                    existing = json.loads(path.read_text(encoding="utf-8"))
                    if verify(existing):
                        versions = existing.get("versions") or {}
                    else:
                        log.warning(
                            "workflow %s failed its integrity check; not extending it",
                            workflow.workflow_id,
                        )
                        return False
                except (OSError, json.JSONDecodeError):
                    versions = {}

            versions[str(workflow.version)] = workflow.to_dict()
            payload = {
                "workflow_id": workflow.workflow_id,
                "latest_version": max(int(v) for v in versions),
                "versions": versions,
            }
            try:
                path.write_text(
                    json.dumps(stamp(payload), ensure_ascii=False, default=str), encoding="utf-8"
                )
            except OSError as exc:
                log.warning("could not save workflow %s: %s", workflow.workflow_id, exc)
                return False
        return True

    def load(self, workflow_id: str, version: int | None = None) -> Workflow | None:
        """A specific version, or the latest. None if absent or tampered with."""
        path = self._path(workflow_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if not verify(payload):
            # A definition runs unattended on a schedule. If we cannot prove it
            # is the one the user approved, it does not run.
            log.error(
                "workflow %s failed its integrity check; refusing to load it", workflow_id
            )
            return None

        versions = payload.get("versions") or {}
        key = str(version if version is not None else payload.get("latest_version", 1))
        data = versions.get(key)
        return Workflow.from_dict(data) if data else None

    def versions(self, workflow_id: str) -> list[int]:
        path = self._path(workflow_id)
        if not path.is_file():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not verify(payload):
            return []
        return sorted(int(v) for v in (payload.get("versions") or {}))

    def list(self) -> list[Workflow]:
        """Every workflow at its latest version. Tampered files are skipped."""
        out: list[Workflow] = []
        for path in sorted(self.directory.glob("*.json")):
            workflow = self.load(path.stem)
            if workflow is not None:
                out.append(workflow)
        return out

    def delete(self, workflow_id: str) -> bool:
        with self._lock:
            try:
                path = self._path(workflow_id)
                existed = path.is_file()
                path.unlink(missing_ok=True)
                return existed
            except OSError:
                return False


class ExecutionStore:
    """In-flight and finished runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def directory(self) -> Path:
        path = settings.data_dir / "workflows" / "executions"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def history_path(self) -> Path:
        path = settings.data_dir / "workflows"
        path.mkdir(parents=True, exist_ok=True)
        return path / "history.jsonl"

    def _path(self, execution_id: str) -> Path:
        return self.directory / f"{_safe(execution_id)}.json"

    def save(self, execution: WorkflowExecution) -> bool:
        """Checkpoint a run (step 19). Cheap enough to call after every step."""
        with self._lock:
            try:
                self._path(execution.execution_id).write_text(
                    json.dumps(stamp(execution.to_dict()), ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
            except OSError as exc:
                log.warning("could not checkpoint %s: %s", execution.execution_id, exc)
                return False
        return True

    def load(self, execution_id: str) -> WorkflowExecution | None:
        path = self._path(execution_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not verify(payload):
            log.warning("execution %s failed its integrity check; ignoring", execution_id)
            return None
        return WorkflowExecution.from_dict(payload)

    def active(self) -> list[WorkflowExecution]:
        """Runs that have not reached a terminal state."""
        out: list[WorkflowExecution] = []
        for path in sorted(self.directory.glob("*.json")):
            execution = self.load(path.stem)
            if execution is not None and not execution.state.terminal:
                out.append(execution)
        return out

    def finish(self, execution: WorkflowExecution) -> None:
        """Move a finished run into history and drop its live checkpoint."""
        self.save(execution)
        with self._lock:
            try:
                with self.history_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(stamp(execution.to_dict()), ensure_ascii=False, default=str)
                        + "\n"
                    )
            except OSError as exc:
                log.warning("could not write workflow history: %s", exc)
            try:
                self._path(execution.execution_id).unlink(missing_ok=True)
            except OSError:
                pass

    def history(self, limit: int = 100, workflow_id: str = "") -> list[dict[str, Any]]:
        """Finished runs, newest last. Tampered rows are dropped."""
        if not self.history_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        try:
            with self.history_path.open("r", encoding="utf-8") as fh:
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
                    if workflow_id and entry.get("workflow_id") != workflow_id:
                        continue
                    rows.append(entry)
        except OSError as exc:
            log.warning("could not read workflow history: %s", exc)
        return rows[-limit:]

    def sweep(self) -> list[WorkflowExecution]:
        """Startup: runs interrupted by a shutdown or crash (step 18).

        Marked PAUSED, never resumed automatically. A workflow half-way through
        changing the desktop must not continue into a machine that has moved on
        without the user saying so.
        """
        interrupted: list[WorkflowExecution] = []
        for execution in self.active():
            if execution.state in {ExecutionState.RUNNING, ExecutionState.RECOVERING}:
                execution.state = ExecutionState.PAUSED
                execution.error = "interrupted by a shutdown or crash; resume is your decision"
                self.save(execution)
                interrupted.append(execution)
                log.warning(
                    "workflow execution %s was interrupted at step '%s'",
                    execution.execution_id,
                    execution.current_step,
                )
        return interrupted

    def clear(self) -> None:
        with self._lock:
            for path in list(self.directory.glob("*.json")):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                self.history_path.unlink(missing_ok=True)
            except OSError:
                pass


workflows = WorkflowStore()
executions = ExecutionStore()
