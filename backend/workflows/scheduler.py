"""Persistent workflow schedules (phase 12, step 6).

The spec's requirement is explicit and it is the interesting part: *do not use
an in-memory-only scheduler; scheduled workflows must survive a restart.* So
the schedule state — when each workflow last ran and when it is next due — is
written to disk, integrity-stamped like everything else, and reloaded on
startup.

The design decision that follows from persistence is what to do about a run
that was missed while the process was down. Firing everything that came due
overnight the moment Nexus starts is the classic scheduler failure: you open
your laptop and six workflows begin driving the desktop at once. So a missed
occurrence is **skipped, recorded, and reported** — `due()` only returns
workflows whose scheduled moment has arrived while the scheduler was actually
watching, and `missed()` tells the UI what was skipped so the user can run it by
hand if they want it.

No new dependency. `apscheduler` would bring a thread pool, a job store and a
second notion of time into a process that already has an event loop; a tick that
asks "what is due now" is a few lines and is trivially testable because `due()`
takes the current time as an argument rather than reading the clock itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from app.config import settings
from memory.integrity import stamp, verify
from workflows.models import ScheduleKind, Trigger, TriggerType, Workflow, WorkflowStatus

log = logging.getLogger("nexus.workflows.scheduler")

#: How often the tick loop wakes. A minute-resolution schedule needs a check
#: well inside a minute; 20s gives margin without spinning.
TICK_SECONDS = 20.0

#: An occurrence more than this far in the past is "missed", not "due". Without
#: it, starting Nexus at noon would immediately fire the 9am workflow.
GRACE_SECONDS = 120.0


def _now() -> datetime:
    return datetime.now(timezone.utc).astimezone()


def _parse_hhmm(at: str) -> tuple[int, int] | None:
    parts = (at or "").strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour, minute


def next_occurrence(trigger: Trigger, *, after: datetime) -> datetime | None:
    """When this schedule next fires strictly after `after`. None if never.

    Local time deliberately: "every weekday at 9am" means nine in the morning
    where the user is, and computing it in UTC would silently shift it by the
    timezone offset and again by daylight saving.
    """
    if trigger.type is not TriggerType.SCHEDULE:
        return None

    kind = trigger.schedule_kind
    if kind is ScheduleKind.INTERVAL:
        seconds = max(60, int(trigger.interval_seconds or 0))
        return after + timedelta(seconds=seconds)

    clock = _parse_hhmm(trigger.at)
    if clock is None:
        return None
    hour, minute = clock

    candidate = after.astimezone().replace(
        hour=hour, minute=minute, second=0, microsecond=0
    )
    if candidate <= after:
        candidate += timedelta(days=1)

    if kind is ScheduleKind.ONCE or kind is ScheduleKind.DAILY or kind is None:
        return candidate

    if kind is ScheduleKind.WEEKDAYS:
        while candidate.weekday() > 4:  # 5 = Saturday, 6 = Sunday
            candidate += timedelta(days=1)
        return candidate

    if kind is ScheduleKind.WEEKLY:
        wanted = int(trigger.weekday if trigger.weekday is not None else 0)
        wanted = max(0, min(6, wanted))
        while candidate.weekday() != wanted:
            candidate += timedelta(days=1)
        return candidate

    return candidate


@dataclass
class ScheduleEntry:
    """One workflow's schedule state, as persisted."""

    workflow_id: str
    name: str = ""
    trigger: dict[str, Any] = field(default_factory=dict)
    next_run: str = ""
    last_run: str = ""
    last_result: str = ""
    missed_runs: int = 0
    #: Set to False when the workflow is disabled; the row is kept so the
    #: history of when it last ran is not lost by toggling it off and on.
    active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "trigger": self.trigger,
            "next_run": self.next_run,
            "last_run": self.last_run,
            "last_result": self.last_result,
            "missed_runs": self.missed_runs,
            "active": self.active,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScheduleEntry":
        return cls(
            workflow_id=str(data.get("workflow_id", "")),
            name=str(data.get("name", "")),
            trigger=dict(data.get("trigger") or {}),
            next_run=str(data.get("next_run", "")),
            last_run=str(data.get("last_run", "")),
            last_result=str(data.get("last_result", "")),
            missed_runs=int(data.get("missed_runs", 0) or 0),
            active=bool(data.get("active", True)),
        )


Runner = Callable[[str, str], Awaitable[None]]


class WorkflowScheduler:
    """Persistent schedules with a tick loop."""

    def __init__(self) -> None:
        self._entries: dict[str, ScheduleEntry] = {}
        self._lock = threading.Lock()
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._runner: Runner | None = None
        self._missed: list[dict[str, Any]] = []
        self._loaded = False

    def set_runner(self, runner: Runner) -> None:
        """Called as `runner(workflow_id, reason)` when a schedule comes due."""
        self._runner = runner

    # -- persistence ----------------------------------------------------

    @property
    def path(self) -> Path:
        directory = settings.data_dir / "workflows"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / "schedules.json"

    def load(self) -> int:
        """Read persisted schedules. Returns how many were restored."""
        with self._lock:
            self._entries.clear()
            self._loaded = True

            if not self.path.is_file():
                return 0
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("could not read schedules: %s", exc)
                return 0

            if not verify(payload):
                # A schedule file decides what runs unattended. If it cannot be
                # verified, nothing is scheduled — the workflows still exist and
                # the user can start them by hand.
                log.error("schedule file failed its integrity check; ignoring every schedule")
                return 0

            for row in payload.get("schedules") or []:
                try:
                    entry = ScheduleEntry.from_dict(row)
                except (TypeError, ValueError):
                    continue
                if entry.workflow_id:
                    self._entries[entry.workflow_id] = entry
            return len(self._entries)

    def _save_locked(self) -> None:
        payload = {"schedules": [e.to_dict() for e in self._entries.values()]}
        try:
            self.path.write_text(
                json.dumps(stamp(payload), ensure_ascii=False, default=str), encoding="utf-8"
            )
        except OSError as exc:
            log.warning("could not persist schedules: %s", exc)

    def save(self) -> None:
        with self._lock:
            self._save_locked()

    # -- registration ---------------------------------------------------

    def schedule(self, workflow: Workflow, *, now: datetime | None = None) -> ScheduleEntry | None:
        """Start (or update) a workflow's schedule. None if it has none."""
        if workflow.trigger.type is not TriggerType.SCHEDULE:
            self.unschedule(workflow.workflow_id)
            return None
        if workflow.status is not WorkflowStatus.ENABLED:
            self.deactivate(workflow.workflow_id)
            return None

        moment = now or _now()
        upcoming = next_occurrence(workflow.trigger, after=moment)
        if upcoming is None:
            log.warning(
                "workflow '%s' has a schedule trigger with no usable time; not scheduling",
                workflow.name,
            )
            self.unschedule(workflow.workflow_id)
            return None

        with self._lock:
            existing = self._entries.get(workflow.workflow_id)
            entry = ScheduleEntry(
                workflow_id=workflow.workflow_id,
                name=workflow.name,
                trigger=workflow.trigger.to_dict(),
                next_run=upcoming.isoformat(timespec="seconds"),
                last_run=existing.last_run if existing else "",
                last_result=existing.last_result if existing else "",
                missed_runs=existing.missed_runs if existing else 0,
                active=True,
            )
            self._entries[workflow.workflow_id] = entry
            self._save_locked()
        return entry

    def unschedule(self, workflow_id: str) -> bool:
        with self._lock:
            existed = self._entries.pop(workflow_id, None) is not None
            if existed:
                self._save_locked()
        return existed

    def deactivate(self, workflow_id: str) -> bool:
        """Stop firing but keep the history."""
        with self._lock:
            entry = self._entries.get(workflow_id)
            if entry is None:
                return False
            entry.active = False
            entry.next_run = ""
            self._save_locked()
        return True

    # -- the clock ------------------------------------------------------

    def due(self, *, now: datetime | None = None) -> list[ScheduleEntry]:
        """Entries whose moment has arrived. Takes the time as an argument.

        Missed occurrences — more than `GRACE_SECONDS` late, which is what a
        restart produces — are counted and rolled forward instead of fired.
        """
        moment = now or _now()
        ready: list[ScheduleEntry] = []

        with self._lock:
            for entry in self._entries.values():
                if not entry.active or not entry.next_run:
                    continue
                try:
                    scheduled = datetime.fromisoformat(entry.next_run)
                except ValueError:
                    entry.next_run = ""
                    continue
                if scheduled.tzinfo is None:
                    scheduled = scheduled.astimezone()

                if scheduled > moment:
                    continue

                late = (moment - scheduled).total_seconds()
                trigger = Trigger.from_dict(entry.trigger)

                if late > GRACE_SECONDS:
                    entry.missed_runs += 1
                    self._missed.append(
                        {
                            "workflow_id": entry.workflow_id,
                            "name": entry.name,
                            "scheduled_for": entry.next_run,
                            "late_seconds": int(late),
                            "reason": "Nexus was not running when this was due",
                        }
                    )
                    log.warning(
                        "workflow '%s' missed its %s slot by %.0fs; skipping rather than "
                        "firing late", entry.name, entry.next_run, late,
                    )
                else:
                    ready.append(entry)

                upcoming = next_occurrence(trigger, after=moment)
                entry.next_run = upcoming.isoformat(timespec="seconds") if upcoming else ""

                # A one-shot schedule does not roll forward.
                if trigger.schedule_kind is ScheduleKind.ONCE:
                    entry.next_run = ""
                    entry.active = False

            if ready or self._missed:
                self._save_locked()

        return ready

    def record_result(self, workflow_id: str, result: str) -> None:
        with self._lock:
            entry = self._entries.get(workflow_id)
            if entry is None:
                return
            entry.last_run = _now().isoformat(timespec="seconds")
            entry.last_result = result[:120]
            self._save_locked()

    def missed(self, *, clear: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            found = list(self._missed)
            if clear:
                self._missed.clear()
        return found

    # -- the loop -------------------------------------------------------

    async def tick(self, *, now: datetime | None = None) -> list[str]:
        """One scheduling pass. Returns the workflow ids it started."""
        started: list[str] = []
        for entry in self.due(now=now):
            started.append(entry.workflow_id)
            if self._runner is None:
                log.warning(
                    "workflow '%s' is due but no runner is attached to the scheduler", entry.name
                )
                continue
            try:
                await self._runner(entry.workflow_id, f"scheduled ({entry.trigger.get('at', '')})")
            except Exception as exc:  # noqa: BLE001 - one failure must not stop the clock
                log.warning("scheduled run of '%s' failed to start: %s", entry.name, exc)
                self.record_result(entry.workflow_id, f"could not start: {exc}"[:120])
        return started

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("scheduler tick failed: %s", exc)
            await asyncio.sleep(TICK_SECONDS)

    def start(self) -> None:
        if self._running:
            return
        if not self._loaded:
            self.load()
        self._running = True
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None

    @property
    def running(self) -> bool:
        return self._running

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in self._entries.values()]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._missed.clear()
            self._loaded = False
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass


scheduler = WorkflowScheduler()
